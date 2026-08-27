"""
Retrieval-augmented re-ranking layer (Section 6.4, bullet 3): takes the
top-k disease candidates proposed by the graph/few-shot module, retrieves
supporting evidence text for each (via DiseaseTextIndex), and asks an LLM
to re-rank the candidates using that evidence -- "the component expected
to recover the accuracy that pure fine-tuned LLMs lose on unseen
diseases" per the proposal.

Two backends, selected via ``backend=``:

  * ``"local"`` (default) -- a free, open-weight instruction-tuned model
    run locally via `transformers` (Qwen2.5-1.5B-Instruct by default). No
    API key, no per-call cost, runs on a Colab-class GPU (or CPU, slowly).
    This is the recommended default for a student-budget project and for
    a reproducible paper that shouldn't depend on a paid vendor API for
    its core pipeline.
  * ``"anthropic"`` -- calls the Claude API. Needs `pip install anthropic`
    and an ``ANTHROPIC_API_KEY`` environment variable. Optional; useful if
    you want one polished final run with a stronger model, but not
    required for anything in this codebase to work.

Either way, if the selected backend isn't available (package not
installed, no model successfully loaded), ``rerank`` falls back to the
upstream (graph/few-shot) ranking unchanged -- unless ``require_llm=True``,
in which case it raises instead of silently returning a no-op ranking.

Proposal Section 6.5: "Fine-tune the retrieval re-ranker with a
contrastive objective ... using an open-weight or low-cost API LLM to
keep compute costs within a student budget." This module implements
zero-shot / few-shot prompted re-ranking; ``src/baselines/finetuned_llm.py``
is the separate, already-existing LoRA fine-tuning path if you want a
trained (rather than purely prompted) local model instead.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from ..ontology.hpo import HPOntology
from .index import DiseaseTextIndex

RERANK_SYSTEM_PROMPT = (
    "You are assisting a rare-disease diagnostic re-ranking study. You will be given a "
    "patient's phenotype terms and a short list of candidate diseases with supporting "
    "ontology evidence for each. Re-order the candidates from most to least likely given "
    "the evidence.\n\n"
    "Respond with ONLY a JSON list of candidate disease ids in your new order, and nothing "
    "else -- no explanation, no markdown code fences, no leading or trailing text.\n"
    "Example of a valid response, exactly this format:\n"
    "[\"OMIM:123456\", \"ORPHA:789\", \"OMIM:456789\"]"
)

DEFAULT_LOCAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # ungated (Apache 2.0), no HF login/token needed.
# ~3GB download vs. ~6GB for the 3B variant -- meaningfully faster to download and lighter on
# GPU memory, which matters if the Colab session already has other things loaded. If it's still
# too slow/heavy, "Qwen/Qwen2.5-0.5B-Instruct" is smaller still (quality will drop further, but
# it'll run almost anywhere). Pass --llm-model to override without touching this file.

# module-level cache so the model is loaded once, not once per case (there can be
# thousands of eval cases in a full run -- reloading per call would be catastrophic)
_LOCAL_MODEL_CACHE: Dict[str, Tuple[object, object, str]] = {}  # model_name -> (tokenizer, model, device)
_LOCAL_LOAD_FAILURE_LOGGED: Dict[str, bool] = {}

# [v10 FIX] rerank() falls back to the input ordering on three separate failure
# modes, all silent. Without counting them, a run where the LLM never produced a
# single usable ranking looks identical in results/*.json to one where it worked.
# Call rerank_stats_report() after an evaluation and put the number in the write-up.
RERANK_STATS: Dict[str, int] = {"calls": 0, "reranked": 0, "backend_unavailable": 0, "unparseable": 0}


def reset_rerank_stats() -> None:
    for key in RERANK_STATS:
        RERANK_STATS[key] = 0


def rerank_stats_report() -> str:
    calls = RERANK_STATS["calls"]
    if calls == 0:
        return "[reranker] no rerank() calls were made."
    pct = 100.0 * RERANK_STATS["reranked"] / calls
    msg = (
        f"[reranker] {RERANK_STATS['reranked']}/{calls} cases actually re-ranked ({pct:.1f}%); "
        f"{RERANK_STATS['backend_unavailable']} fell back because the backend was unavailable, "
        f"{RERANK_STATS['unparseable']} because the model output could not be parsed."
    )
    if pct < 50.0:
        msg += (
            "\n[reranker] WARNING: the majority of cases were NOT re-ranked. Any "
            "'raresight_full' number from this run mostly reflects the upstream ranking, "
            "not retrieval augmentation. Do not report it as a retrieval result."
        )
    return msg


def _build_prompt(query_terms: Sequence[str], onto: HPOntology, candidates: List[str], index: DiseaseTextIndex) -> str:
    term_names = [onto.name_of.get(t, t) for t in query_terms]
    lines = [f"Patient phenotypes: {', '.join(term_names)}", "", "Candidates:"]
    for did in candidates:
        name = onto.disease_name.get(did, did)
        evidence = index.document_for(did)
        evidence = evidence[:300]
        lines.append(f"- id={did} name={name} evidence_terms={evidence}")
    return "\n".join(lines)


# ------------------------------------------------------------- local backend
def _load_local_model(model_name: str, verbose: bool = True):
    if model_name in _LOCAL_MODEL_CACHE:
        cached = _LOCAL_MODEL_CACHE[model_name]
        if cached is None:
            raise RuntimeError(f"Local model '{model_name}' previously failed to load (see earlier log); not retrying.")
        return cached
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        _LOCAL_MODEL_CACHE[model_name] = None
        raise RuntimeError(
            "Local LLM backend needs `torch` and `transformers`. "
            f"Install with: pip install -r requirements-llm.txt (import error: {e})"
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if verbose:
        if device == "cpu":
            print(
                f"[reranker] WARNING: loading {model_name} on CPU (no CUDA GPU detected). "
                "Re-ranking thousands of cases on CPU will be slow -- a free Colab GPU "
                "runtime is strongly recommended for a full evaluation run."
            )
        else:
            print(f"[reranker] loading {model_name} on {device} (first call only, then cached) ...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
        model.eval()
    except Exception as e:
        # Network failure, missing/gated repo, out-of-memory, etc. Cache the failure
        # so we don't re-attempt a doomed multi-second download on every one of
        # potentially thousands of cases -- fail once, fall back for the rest of
        # the run, exactly like a missing ANTHROPIC_API_KEY does for that backend.
        hint = ""
        if "Could not import module" in str(e) or "requirements defined correctly" in str(e):
            hint = (
                "\n[reranker] This specific error usually means `transformers` was upgraded "
                "by pip AFTER it was already imported earlier in the same Python session "
                "(a classic Colab gotcha) -- the new architecture class isn't visible until "
                "the runtime is restarted. Fix: Runtime > Restart session in Colab, then "
                "re-run from the cell that installs requirements-llm.txt onward, WITHOUT "
                "running anything that imports `src.*` or `transformers` before the install."
            )
        _LOCAL_MODEL_CACHE[model_name] = None
        raise RuntimeError(f"Failed to load local model '{model_name}': {type(e).__name__}: {e}{hint}")
    _LOCAL_MODEL_CACHE[model_name] = (tokenizer, model, device)
    return tokenizer, model, device


def _call_local_llm(prompt: str, model_name: str = DEFAULT_LOCAL_MODEL, max_new_tokens: int = 120) -> Optional[str]:
    try:
        tokenizer, model, device = _load_local_model(model_name)
    except RuntimeError as e:
        if not _LOCAL_LOAD_FAILURE_LOGGED.get(model_name):
            print(f"[reranker] {e}\n[reranker] Falling back to the upstream (graph/few-shot) ranking for all cases.")
            _LOCAL_LOAD_FAILURE_LOGGED[model_name] = True
        return None

    import torch

    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": RERANK_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        templated = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
        # FIX (debugging session): apply_chat_template's return type differs across
        # transformers versions -- some return a raw input_ids Tensor (the case this
        # code was originally written for), others return a BatchEncoding/dict with
        # input_ids + attention_mask (observed on a newer transformers release, where
        # torch.ones_like(templated) crashed because templated wasn't a Tensor at all).
        # Handle both so this doesn't silently depend on which version happens to be
        # installed.
        if isinstance(templated, torch.Tensor):
            input_ids = templated.to(device)
            attention_mask = torch.ones_like(input_ids)
        else:
            templated = templated.to(device)
            input_ids = templated["input_ids"]
            attention_mask = templated.get("attention_mask", torch.ones_like(input_ids))
    else:
        # fallback for tokenizers without a chat template (e.g. base LMs, or the
        # from-scratch tokenizer used in offline tests): plain concatenation
        text = RERANK_SYSTEM_PROMPT + "\n\n" + prompt + "\n\nAnswer:"
        enc = tokenizer(text, return_tensors="pt").to(device)
        input_ids, attention_mask = enc["input_ids"], enc["attention_mask"]

    # defensive: leave room for max_new_tokens within the model's context window,
    # so an unusually long candidate-evidence prompt can't crash generation
    max_ctx = getattr(model.config, "n_positions", None) or getattr(model.config, "max_position_embeddings", None)
    if max_ctx is not None and input_ids.shape[1] > max_ctx - max_new_tokens:
        keep = max(1, max_ctx - max_new_tokens)
        input_ids = input_ids[:, -keep:]
        attention_mask = attention_mask[:, -keep:]

    with torch.no_grad():
        try:
            out = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy: deterministic, appropriate for a structured-output task
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        except Exception as e:
            print(f"[reranker] generation failed for one case ({type(e).__name__}: {e}); falling back for this case only.")
            return None
    generated = out[0][input_ids.shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


# ---------------------------------------------------------- anthropic backend
def _call_anthropic_llm(prompt: str, model: str = "claude-sonnet-4-6", max_tokens: int = 512) -> Optional[str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic  # optional dependency; pip install anthropic
    except ImportError:
        return None
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=RERANK_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")


# ------------------------------------------------------------- JSON parsing
_JSON_LIST_RE = re.compile(r"\[.*\]", re.DOTALL)


def _parse_ranking(raw: str, candidates: List[str]) -> Optional[List[str]]:
    """Parse the model's response into an ordered candidate list. Smaller local
    models are less reliable than Claude about emitting *only* JSON (they may add
    a stray sentence, markdown fences, etc.), so this tries a direct parse first
    and falls back to extracting the first [...] substring before giving up."""
    for candidate_text in (raw.strip(), _extract_bracketed(raw)):
        if candidate_text is None:
            continue
        try:
            parsed = json.loads(candidate_text)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(parsed, list):
            continue
        reordered = [d for d in parsed if isinstance(d, str) and d in candidates]
        reordered += [d for d in candidates if d not in reordered]
        return reordered
    return None


def _extract_bracketed(raw: str) -> Optional[str]:
    m = _JSON_LIST_RE.search(raw)
    return m.group(0) if m else None


# --------------------------------------------------------------- public API
def rerank(
    query_terms: Sequence[str],
    candidates: List[str],
    onto: HPOntology,
    index: DiseaseTextIndex,
    backend: str = "local",
    model_name: Optional[str] = None,
    require_llm: bool = False,
) -> List[str]:
    """Re-rank `candidates` (already ordered by the graph/few-shot module,
    best first) using retrieved evidence + an LLM call. Falls back to the
    input order (== the upstream ranking) if the selected backend isn't
    available, unless require_llm=True.

    backend: "local" (default, free open-weight model via transformers) or
    "anthropic" (Claude API, needs ANTHROPIC_API_KEY).
    """
    prompt = _build_prompt(query_terms, onto, candidates, index)
    RERANK_STATS["calls"] += 1

    if backend == "local":
        raw = _call_local_llm(prompt, model_name=model_name or DEFAULT_LOCAL_MODEL)
    elif backend == "anthropic":
        raw = _call_anthropic_llm(prompt, model=model_name or "claude-sonnet-4-6")
    else:
        raise ValueError(f"Unknown backend '{backend}'. Use 'local' or 'anthropic'.")

    if raw is None:
        if require_llm:
            raise RuntimeError(
                f"backend='{backend}' is not available right now (missing package, missing "
                f"API key, or model failed to load -- check the printed warnings above) and "
                f"require_llm=True. Fix that, or call with require_llm=False to fall back to "
                f"the upstream ranking."
            )
        RERANK_STATS["backend_unavailable"] += 1
        return candidates

    parsed = _parse_ranking(raw, candidates)
    if parsed is None:
        RERANK_STATS["unparseable"] += 1
        return candidates
    RERANK_STATS["reranked"] += 1
    return parsed
