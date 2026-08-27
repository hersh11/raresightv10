"""
Apply the two v10 code fixes in place, with verification.

Run from the repository root:   python tools/apply_fixes.py
Check without writing:          python tools/apply_fixes.py --dry-run

FIX 1 -- src/model/raresight.py: union shortlist ordering
---------------------------------------------------------
``RareSight.rank()`` built the ``shortlist_source="union"`` shortlist as
``graph_top(10) + onto_top(10)``, in that order. When the local reranker
returns the input order unchanged -- which ``rerank()`` does on any model-load
failure, generation failure, or unparseable output -- the strong ontology
candidates end up at ranks 11-18, parked behind ten weak graph candidates.

Measured on the v9 pilot (unseen_test, n=60):

    raresight_full   R@1 = 0.0%   R@10 = 16.7%   R@18 = 91.7%

The answer was present in the shortlist 91.7% of the time and was buried below
the reported cutoff essentially always. Putting the ontology candidates first
means the worst case (reranker does nothing) degrades to the ontology baseline
instead of to zero.

FIX 2 -- src/retrieval/reranker.py: fallback instrumentation
-------------------------------------------------------------
``rerank()`` silently returns the input ranking on three different failure
modes. A run in which the LLM never once produced usable output is currently
indistinguishable in the results file from a run in which it worked perfectly.
This adds a counter and ``rerank_stats_report()`` so every run can state what
fraction of cases the reranker actually re-ranked. Report that number in the
thesis alongside any raresight_full result.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

FIXES = [
    {
        "name": "union shortlist ordering (ontology candidates first)",
        "path": "src/model/raresight.py",
        "old": """                shortlist = list(dict.fromkeys(graph_top + onto_top))  # dedupe, preserve order""",
        "new": """                # [v10 FIX] Ontology candidates FIRST. rerank() falls back to the input
                # order on model-load failure, generation failure, or unparseable output,
                # so whatever leads this list is what gets reported in the worst case.
                # Graph-first buried the ontology candidates at ranks 11-18: measured
                # R@10=16.7% vs R@18=91.7% on the v9 pilot (unseen_test). Ontology-first
                # means a dead reranker degrades to the baseline, not to zero.
                shortlist = list(dict.fromkeys(onto_top + graph_top))  # dedupe, preserve order""",
    },
    {
        "name": "reranker fallback counters (declaration)",
        "path": "src/retrieval/reranker.py",
        "old": """_LOCAL_LOAD_FAILURE_LOGGED: Dict[str, bool] = {}""",
        "new": '''_LOCAL_LOAD_FAILURE_LOGGED: Dict[str, bool] = {}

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
            "\\n[reranker] WARNING: the majority of cases were NOT re-ranked. Any "
            "'raresight_full' number from this run mostly reflects the upstream ranking, "
            "not retrieval augmentation. Do not report it as a retrieval result."
        )
    return msg''',
    },
    {
        "name": "reranker fallback counters (call site)",
        "path": "src/retrieval/reranker.py",
        "old": """    prompt = _build_prompt(query_terms, onto, candidates, index)

    if backend == "local":""",
        "new": """    prompt = _build_prompt(query_terms, onto, candidates, index)
    RERANK_STATS["calls"] += 1

    if backend == "local":""",
    },
    {
        "name": "reranker fallback counters (unavailable branch)",
        "path": "src/retrieval/reranker.py",
        "old": """                f"the upstream ranking."
            )
        return candidates

    parsed = _parse_ranking(raw, candidates)
    return parsed if parsed is not None else candidates""",
        "new": """                f"the upstream ranking."
            )
        RERANK_STATS["backend_unavailable"] += 1
        return candidates

    parsed = _parse_ranking(raw, candidates)
    if parsed is None:
        RERANK_STATS["unparseable"] += 1
        return candidates
    RERANK_STATS["reranked"] += 1
    return parsed""",
    },
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    ap.add_argument("--root", default=".", help="repository root (default: current directory)")
    args = ap.parse_args()

    root = Path(args.root)
    applied, already, failed = 0, 0, 0

    for fix in FIXES:
        path = root / fix["path"]
        if not path.exists():
            print(f"[FAIL] {fix['name']}: {path} does not exist")
            failed += 1
            continue
        text = path.read_text()

        if fix["new"] in text:
            print(f"[skip] {fix['name']}: already applied")
            already += 1
            continue

        count = text.count(fix["old"])
        if count == 0:
            print(f"[FAIL] {fix['name']}: anchor text not found in {fix['path']}.")
            print("       Your copy of this file differs from the v9 tree these fixes were written "
                  "against. Apply the change by hand -- the docstring at the top of this script "
                  "explains exactly what each fix does and why.")
            failed += 1
            continue
        if count > 1:
            print(f"[FAIL] {fix['name']}: anchor text appears {count} times in {fix['path']}; refusing to guess.")
            failed += 1
            continue

        if args.dry_run:
            print(f"[would apply] {fix['name']} -> {fix['path']}")
        else:
            path.write_text(text.replace(fix["old"], fix["new"]))
            print(f"[applied] {fix['name']} -> {fix['path']}")
        applied += 1

    print(f"\n{applied} applied, {already} already present, {failed} failed")
    if failed:
        print("Fix the failures above before running any experiment that uses --shortlist-source.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
