"""
Complementarity and fusion-ceiling analysis.

Runs over any ``*_with_rankings.json`` written by src/eval/evaluate.py and
answers the question that decides whether *any* fusion or re-ranking scheme
can beat the ontology-similarity baseline:

    On the cases where the baseline's top-1 is WRONG, how often is
    RareSight's top-1 RIGHT?

If that number is near zero, the two methods are not making independent
errors, and the best achievable result from combining them -- the "oracle
union", a magic per-case selector that always picks whichever method is
correct -- is barely above the baseline alone. Every real fusion rule,
re-ranking layer, or weighted rank combination is bounded by that oracle,
so no amount of tuning can exceed it. That bound is the load-bearing
result; report it before reporting any individual fusion number.

The script also reproduces three fusion families directly from the saved
rankings (no re-run, no GPU needed), so you can show in the write-up that
the failure is not specific to the percentile-rank rule in
src/model/fusion.py:

  * percentile-rank linear blend (what fusion.py implements)
  * weighted reciprocal-rank fusion (RRF)
  * restricted re-order (keep the baseline order, let RareSight re-sort
    only its own top-N window)

Usage
-----
python analysis/complementarity.py results/full_run_with_rankings.json
python analysis/complementarity.py results/full_run_with_rankings.json \
    --baseline ontology_similarity_baseline \
    --against raresight_graph_only,raresight_graph_fewshot,raresight_full \
    --out results/complementarity.json
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Sequence, Set, Tuple


# ------------------------------------------------------- streaming JSON read
def stream_extract(path: str, wanted: Set[Tuple[str, str]]) -> Dict[Tuple[str, str], Dict]:
    """Pull only the (split, method) -> {rankings, gold} entries we need out of a
    potentially multi-hundred-MB results file, without loading the whole document.

    Relies on the exact ``json.dumps(..., indent=2)`` layout that
    ``src/eval/evaluate.py:_write_results`` produces. If the layout ever changes,
    ``load_rankings`` falls back to a plain ``json.load``.
    """
    out: Dict[Tuple[str, str], Dict] = {}
    split = method = field = None
    buf: List[str] = []
    with open(path) as fh:
        for line in fh:
            stripped = line.rstrip("\n")
            body = stripped.strip()
            indent = len(stripped) - len(stripped.lstrip(" "))
            if field is not None:
                buf.append(body)
                if indent == 6 and body.rstrip(",") == "]":
                    txt = " ".join(buf)
                    txt = txt[txt.index("[") :].rstrip(",")
                    out.setdefault((split, method), {})[field] = json.loads(txt)
                    field, buf = None, []
                continue
            if indent == 2 and body.endswith("{"):
                split, method = body.split('"')[1], None
            elif indent == 4 and body.endswith("{"):
                method = body.split('"')[1]
            elif indent == 6 and (split, method) in wanted and '"' in body:
                key = body.split('"')[1]
                if key in ("rankings", "gold") and body.endswith("["):
                    field = key
                    buf = [body.split(":", 1)[1].strip()]
    return out


def load_rankings(path: str, wanted: Set[Tuple[str, str]]) -> Dict[Tuple[str, str], Dict]:
    try:
        data = stream_extract(path, wanted)
        if data and all("rankings" in v and "gold" in v for v in data.values()):
            return data
    except Exception as e:  # noqa: BLE001 -- fall back rather than fail the analysis
        print(f"[complementarity] streaming parse failed ({type(e).__name__}: {e}); falling back to json.load")
    size_mb = os.path.getsize(path) / 1e6
    if size_mb > 400:
        print(f"[complementarity] WARNING: loading {size_mb:.0f}MB with json.load -- needs several GB of RAM.")
    raw = json.load(open(path))
    return {
        (s, m): {"rankings": v["rankings"], "gold": v["gold"]}
        for s, methods in raw.items()
        for m, v in methods.items()
        if (s, m) in wanted and isinstance(v, dict) and "rankings" in v
    }


# -------------------------------------------------------------------- metrics
def recall_at(rankings: List[List[str]], gold: List[str], k: int) -> float:
    return sum(g in r[:k] for r, g in zip(rankings, gold)) / len(gold)


def mrr(rankings: List[List[str]], gold: List[str]) -> float:
    total = 0.0
    for r, g in zip(rankings, gold):
        if g in r:
            total += 1.0 / (r.index(g) + 1)
    return total / len(gold)


# -------------------------------------------------------------------- fusion
def _positions(rankings: List[List[str]]) -> List[Dict[str, int]]:
    return [{d: i for i, d in enumerate(r)} for r in rankings]


def percentile_fusion(B, R, alpha: float) -> List[List[str]]:
    """fused = alpha * baseline_percentile + (1-alpha) * raresight_percentile.

    This is rank-equivalent to src/model/fusion.py. Note the scale problem it
    creates: with N candidates, adjacent percentile ranks differ by only 1/N, so
    for N=557 a weight as small as (1-alpha)=0.1 on a near-random second ranking
    is enough to completely reorder the baseline's top candidates.
    """
    pB, pR, n = _positions(B), _positions(R), len(B[0])
    cands = B[0]
    fused = []
    for i in range(len(B)):
        a, b = pB[i], pR[i]
        fused.append(sorted(cands, key=lambda d: -(alpha * (1 - a[d] / n) + (1 - alpha) * (1 - b[d] / n))))
    return fused


def rrf_fusion(B, R, weight_baseline: float, k: int = 10) -> List[List[str]]:
    """Weighted reciprocal-rank fusion: sum of w / (k + rank). Unlike a percentile
    blend, RRF concentrates almost all of its mass on the very top ranks, so it
    degrades far more gracefully when one input ranking is weak."""
    pB, pR = _positions(B), _positions(R)
    cands = B[0]
    fused = []
    for i in range(len(B)):
        a, b = pB[i], pR[i]
        fused.append(
            sorted(cands, key=lambda d: -(weight_baseline / (k + a[d] + 1) + (1 - weight_baseline) / (k + b[d] + 1)))
        )
    return fused


def restricted_reorder(B, R, n_window: int) -> List[List[str]]:
    """Keep the baseline ranking, but let RareSight re-sort its first n_window
    entries. The most conservative possible way to give the learned model a say."""
    pR = _positions(R)
    return [sorted(B[i][:n_window], key=lambda d: pR[i][d]) + B[i][n_window:] for i in range(len(B))]


# ------------------------------------------------------------------- analysis
def analyse_pair(B, R, gold, name: str, verbose: bool = True) -> Dict:
    n = len(gold)
    base_wrong = [i for i in range(n) if B[i][0] != gold[i]]
    base_right = n - len(base_wrong)
    rescues_top1 = sum(1 for i in base_wrong if R[i][0] == gold[i])
    rescues_top5 = sum(1 for i in base_wrong if gold[i] in R[i][:5])
    agrees = sum(1 for i in range(n) if B[i][0] == gold[i] and R[i][0] == gold[i])
    oracle = (base_right + rescues_top1) / n

    result = {
        "method": name,
        "n": n,
        "baseline_recall_at_1": recall_at(B, gold, 1),
        "method_recall_at_1": recall_at(R, gold, 1),
        "method_recall_at_5": recall_at(R, gold, 5),
        "method_mrr": mrr(R, gold),
        "baseline_misses": len(base_wrong),
        "rescued_at_top1": rescues_top1,
        "rescued_at_top5": rescues_top5,
        "rescue_rate_top1": rescues_top1 / max(1, len(base_wrong)),
        "agreement_when_baseline_right": agrees / max(1, base_right),
        "oracle_union_recall_at_1": oracle,
        "oracle_headroom_points": (oracle - recall_at(B, gold, 1)) * 100,
    }

    if verbose:
        print(f"\n  --- {name} ---")
        print(f"    R@1 {result['method_recall_at_1']*100:6.2f}%   "
              f"R@5 {result['method_recall_at_5']*100:6.2f}%   MRR {result['method_mrr']*100:6.2f}%")
        print(f"    baseline is wrong on {len(base_wrong)} of {n} cases; this method's top-1 is "
              f"correct on {rescues_top1} of them ({result['rescue_rate_top1']*100:.1f}%), "
              f"and has the answer in its top-5 on {rescues_top5}")
        print(f"    ORACLE UNION R@1 = {oracle*100:.2f}%  "
              f"(baseline alone {result['baseline_recall_at_1']*100:.2f}%  ->  "
              f"headroom {result['oracle_headroom_points']:+.2f} points)")
        print("    Every fusion / re-ranking rule combining these two is bounded above by that oracle.")

    return result


def analyse_fusion_families(B, R, gold, verbose: bool = True) -> Dict:
    out: Dict[str, List[Dict]] = {"percentile": [], "rrf": [], "restricted_reorder": []}
    base_r1 = recall_at(B, gold, 1)

    if verbose:
        print(f"\n    fusion families (baseline R@1 = {base_r1*100:.2f}%):")

    for alpha in (0.5, 0.7, 0.9, 0.95, 0.99, 0.995):
        f = percentile_fusion(B, R, alpha)
        rec = {"alpha": alpha, "recall_at_1": recall_at(f, gold, 1), "recall_at_5": recall_at(f, gold, 5), "mrr": mrr(f, gold)}
        out["percentile"].append(rec)
        if verbose:
            print(f"      percentile alpha={alpha:<6} R@1={rec['recall_at_1']*100:6.2f}%  "
                  f"({(rec['recall_at_1']-base_r1)*100:+6.2f} vs baseline)")

    for w in (0.5, 0.8, 0.9, 0.95):
        f = rrf_fusion(B, R, w)
        rec = {"weight_baseline": w, "recall_at_1": recall_at(f, gold, 1), "recall_at_5": recall_at(f, gold, 5), "mrr": mrr(f, gold)}
        out["rrf"].append(rec)
        if verbose:
            print(f"      rrf w_base={w:<6}    R@1={rec['recall_at_1']*100:6.2f}%  "
                  f"({(rec['recall_at_1']-base_r1)*100:+6.2f} vs baseline)")

    for nw in (3, 5, 10):
        f = restricted_reorder(B, R, nw)
        rec = {"window": nw, "recall_at_1": recall_at(f, gold, 1), "recall_at_5": recall_at(f, gold, 5), "mrr": mrr(f, gold)}
        out["restricted_reorder"].append(rec)
        if verbose:
            print(f"      reorder top-{nw:<3}      R@1={rec['recall_at_1']*100:6.2f}%  "
                  f"({(rec['recall_at_1']-base_r1)*100:+6.2f} vs baseline)")

    return out


def shortlist_burial_check(rankings: List[List[str]], gold: List[str], name: str, depths=(1, 5, 10, 18, 20, 30)) -> Dict:
    """Recall at increasing depth. A large jump between R@10 and R@18/R@20 means the
    right answer is sitting just below the reported cutoff -- the signature of a
    shortlist whose strong candidates were appended AFTER weak ones (see the
    union-ordering bug fixed in tools/apply_fixes.py)."""
    rec = {f"recall_at_{d}": recall_at(rankings, gold, d) for d in depths}
    print(f"    {name:32s} " + "  ".join(f"R@{d}={rec[f'recall_at_{d}']*100:5.1f}%" for d in depths))
    if rec.get("recall_at_18", 0) - rec.get("recall_at_10", 0) > 0.15:
        print("      ^^ large R@10 -> R@18 jump: the answer is being buried just below the cutoff. "
              "Check the shortlist ordering in RareSight.rank().")
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_with_rankings", help="path to a *_with_rankings.json from src/eval/evaluate.py")
    ap.add_argument("--baseline", default="ontology_similarity_baseline")
    ap.add_argument(
        "--against",
        default="raresight_graph_only,raresight_graph_fewshot,raresight_full",
        help="comma-separated method names to compare against the baseline",
    )
    ap.add_argument("--splits", default="seen_test,unseen_test")
    ap.add_argument("--no-fusion", action="store_true", help="skip the fusion-family reproduction (faster)")
    ap.add_argument("--out", default=None, help="optional path to write the analysis as JSON")
    args = ap.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    against = [m.strip() for m in args.against.split(",") if m.strip()]
    wanted = {(s, m) for s in splits for m in [args.baseline] + against}

    print(f"Reading {args.results_with_rankings} ...")
    data = load_rankings(args.results_with_rankings, wanted)

    report: Dict = {"source": args.results_with_rankings, "baseline": args.baseline, "splits": {}}

    for split in splits:
        if (split, args.baseline) not in data:
            print(f"\n[skip] {split}: baseline '{args.baseline}' not found in file")
            continue
        base = data[(split, args.baseline)]
        gold, B = base["gold"], base["rankings"]
        print("\n" + "=" * 78)
        print(f"{split}   n={len(gold)}   candidate pool={len(B[0])}")
        print(f"  {args.baseline}: R@1={recall_at(B,gold,1)*100:.2f}%  "
              f"R@5={recall_at(B,gold,5)*100:.2f}%  R@10={recall_at(B,gold,10)*100:.2f}%  MRR={mrr(B,gold)*100:.2f}%")

        print("\n  recall-at-depth (burial check):")
        depth = {args.baseline: shortlist_burial_check(B, gold, args.baseline)}

        split_report = {"depth_profile": depth, "comparisons": {}}
        for m in against:
            if (split, m) not in data:
                print(f"\n  [skip] method '{m}' not found in file")
                continue
            R = data[(split, m)]["rankings"]
            depth[m] = shortlist_burial_check(R, gold, m)
            entry = analyse_pair(B, R, gold, m)
            if not args.no_fusion:
                entry["fusion_families"] = analyse_fusion_families(B, R, gold)
            split_report["comparisons"][m] = entry

        report["splits"][split] = split_report

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nWrote analysis -> {args.out}")


if __name__ == "__main__":
    main()
