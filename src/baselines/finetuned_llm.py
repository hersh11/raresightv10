"""
Fine-tuned-LLM baseline (Section 6.6): LoRA-fine-tune a small open-weight
causal LM to map a patient's phenotype terms directly to a disease
label, using only the train-split cases. This is the baseline the
proposal expects to perform reasonably on seen-test diseases but to
degrade sharply on unseen-test diseases (the gap RareSight's retrieval
layer is meant to close) — reproducing that gap is the Week-11 milestone
in Section 8.

This is the one component of the codebase that needs a GPU and downloads
a real pretrained model, so it is NOT run as part of tests/test_smoke.py.
Run it yourself with `--dry_run` first (uses a tiny randomly-initialized
model config, no download, no GPU needed) to sanity-check the data
pipeline, then drop `--dry_run` on a GPU machine / Colab for the real
baseline run.

Requires: pip install transformers peft accelerate bitsandbytes (see
requirements-llm.txt). Not installed by default because it is a heavy,
optional dependency set.

Usage
-----
# 1. sanity-check the script with a tiny random model, no download, CPU OK:
python -m src.baselines.finetuned_llm --processed-dir data/processed \\
    --dry_run --epochs 1 --max-steps 5

# 2. real run, e.g. on a Colab T4 / single consumer GPU:
python -m src.baselines.finetuned_llm --processed-dir data/processed \\
    --base-model meta-llama/Llama-3.2-1B-Instruct \\
    --epochs 3 --lora-r 16 --lora-alpha 32 --out results/finetuned_llm.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from ..data.loaders import load_cases_json
from ..data.schema import Case
from ..ontology.hpo import HPOntology


def case_to_prompt(case: Case, onto: HPOntology) -> str:
    names = [onto.name_of.get(t, t) for t in case.hpo_terms]
    return (
        "Patient presents with the following phenotypes: "
        + "; ".join(names)
        + "\nMost likely rare disease diagnosis (give the disease name only):"
    )


def build_sft_examples(cases: List[Case], onto: HPOntology) -> List[dict]:
    examples = []
    for c in cases:
        prompt = case_to_prompt(c, onto)
        target = onto.disease_name.get(c.disease_id, c.disease_id)
        examples.append({"prompt": prompt, "completion": f" {target}"})
    return examples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", required=True)
    ap.add_argument("--hpo-obo", default="data/sample/hp-base.obo")
    ap.add_argument("--hpo-hpoa", default="data/sample/phenotype.hpoa")
    ap.add_argument("--base-model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=None, help="cap steps (useful for --dry_run / quick tests)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="results/finetuned_llm.json")
    ap.add_argument("--dry_run", action="store_true", help="use a tiny randomly-initialized model, no download, CPU-friendly, for pipeline sanity-checking only")
    args = ap.parse_args()

    try:
        import torch
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
        from peft import LoraConfig, get_peft_model
    except ImportError as e:
        raise SystemExit(
            "This baseline needs `transformers`, `peft`, and `torch`.\n"
            "Install with: pip install -r requirements-llm.txt\n"
            f"(import error: {e})"
        )

    onto = HPOntology.from_obo(args.hpo_obo)
    onto.load_hpoa(args.hpo_hpoa)

    processed = Path(args.processed_dir)
    train_cases = load_cases_json(processed / "train.json")
    seen_cases = load_cases_json(processed / "seen_test.json")
    unseen_cases = load_cases_json(processed / "unseen_test.json")

    train_examples = build_sft_examples(train_cases, onto)
    print(f"Built {len(train_examples)} SFT examples from {len(train_cases)} train cases.")

    if args.dry_run:
        print("[dry_run] Training a tiny local BPE tokenizer + randomly-initialized GPT-2-architecture "
              "model on the fly. No network access, no Hugging Face Hub download.")
        from tokenizers import Tokenizer as RawTokenizer
        from tokenizers import models, pre_tokenizers, decoders, trainers
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

        corpus = [ex["prompt"] + ex["completion"] for ex in train_examples] or ["placeholder disease text"]
        raw_tok = RawTokenizer(models.BPE(unk_token="<unk>"))
        raw_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        raw_tok.decoder = decoders.ByteLevel()
        bpe_trainer = trainers.BpeTrainer(
            vocab_size=2000, min_frequency=1, special_tokens=["<|endoftext|>", "<pad>", "<unk>"]
        )
        raw_tok.train_from_iterator(corpus, trainer=bpe_trainer)
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw_tok, eos_token="<|endoftext|>", pad_token="<pad>", unk_token="<unk>")
        config = GPT2Config(
            vocab_size=tokenizer.vocab_size,
            n_layer=2,
            n_head=2,
            n_embd=64,
            n_positions=256,
            bos_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        model = GPT2LMHeadModel(config)
        model.resize_token_embeddings(len(tokenizer))
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.base_model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"] if not args.dry_run else ["c_attn"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def tokenize_fn(ex):
        text = ex["prompt"] + ex["completion"] + tokenizer.eos_token
        enc = tokenizer(text, truncation=True, max_length=256, padding="max_length")
        enc["labels"] = list(enc["input_ids"])
        return enc

    try:
        from datasets import Dataset
    except ImportError:
        raise SystemExit("This baseline also needs `pip install datasets`.")

    ds = Dataset.from_list(train_examples).map(tokenize_fn, remove_columns=["prompt", "completion"])

    training_args = TrainingArguments(
        output_dir="checkpoints/finetuned_llm_lora",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        logging_steps=5,
        save_strategy="no",
        max_steps=args.max_steps if args.max_steps else -1,
        report_to=[],
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=ds)
    trainer.train()

    # Greedy-decode a disease-name string for each eval case and match it back
    # to a disease_id by nearest string match against onto.disease_name, since
    # a free-text LLM baseline does not natively output a controlled disease
    # vocabulary id. This is a simplification worth flagging explicitly in the
    # paper's baseline description (Section 6.6 lists this as a baseline to
    # implement, not the exact decoding-to-id procedure).
    def predict_disease_name(case: Case) -> str:
        prompt = case_to_prompt(case, onto)
        inputs = tokenizer(prompt, return_tensors="pt")
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return text.strip()

    def nearest_disease_id(predicted_name: str) -> str:
        # crude but dependency-free nearest-neighbor match on disease name strings
        best_id, best_score = None, -1.0
        pred_tokens = set(predicted_name.lower().split())
        for did, name in onto.disease_name.items():
            name_tokens = set((name or "").lower().split())
            if not name_tokens:
                continue
            overlap = len(pred_tokens & name_tokens) / max(1, len(name_tokens))
            if overlap > best_score:
                best_score, best_id = overlap, did
        return best_id or ""

    results = {}
    for split_name, cases in [("seen_test", seen_cases), ("unseen_test", unseen_cases)]:
        preds, gold = [], []
        for c in cases:
            name = predict_disease_name(c)
            preds.append([nearest_disease_id(name)])  # single-guess "ranking"
            gold.append(c.disease_id)
        acc = sum(p[0] == g for p, g in zip(preds, gold)) / max(1, len(gold))
        results[split_name] = {"n": len(gold), "top1_accuracy": acc}
        print(f"{split_name}: top-1 accuracy = {acc:.3f} (n={len(gold)})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
