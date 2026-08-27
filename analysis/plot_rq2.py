"""
Turn results/rq2_sweep.json into the RQ2 figure and a LaTeX-ready table.

    python analysis/plot_rq2.py results/rq2_sweep.json --out-dir results/figures

Produces, per split:
  * rq2_<split>.png   -- Recall@1 vs number of available HPO terms, one line
                         per method, with the spread across truncation repeats
                         drawn as a shaded band (that band is the honest error
                         bar here: which 2 of a patient's terms survive matters
                         more than case-resampling noise does)
  * rq2_table.tex     -- the same numbers as a booktabs table
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from typing import Dict, List

PRETTY = {
    "ontology_similarity_baseline": "Ontology similarity (Resnik BMA)",
    "retrieval_only_baseline": "Retrieval only (TF-IDF)",
    "raresight_graph_only": "RareSight (graph only)",
    "raresight_graph_fewshot": "RareSight (graph + few-shot)",
}

KEY_RE = re.compile(r"^k_(?P<k>full|\d+)(?:__rep(?P<rep>\d+))?__(?P<method>.+)$")


def collect(results: Dict) -> Dict[str, Dict[str, Dict[str, List[float]]]]:
    """-> {split: {method: {k: [r1 per repeat]}}}"""
    out: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for split, entries in results.items():
        per_method: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for key, val in entries.items():
            if key == "_meta" or not isinstance(val, dict) or "recall_at_1" not in val:
                continue
            m = KEY_RE.match(key)
            if not m:
                continue
            per_method[m.group("method")][m.group("k")].append(val["recall_at_1"][0])
        out[split] = {k: dict(v) for k, v in per_method.items()}
    return out


def k_order(keys) -> List[str]:
    nums = sorted((k for k in keys if k != "full"), key=int)
    return nums + (["full"] if "full" in keys else [])


def make_plot(split: str, per_method: Dict[str, Dict[str, List[float]]], out_dir: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = k_order({k for m in per_method.values() for k in m})
    xs = list(range(len(ks)))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, points in sorted(per_method.items()):
        means, los, his = [], [], []
        for k in ks:
            vals = points.get(k, [])
            if not vals:
                means.append(float("nan")); los.append(float("nan")); his.append(float("nan"))
                continue
            means.append(sum(vals) / len(vals) * 100)
            los.append(min(vals) * 100)
            his.append(max(vals) * 100)
        ax.plot(xs, means, marker="o", label=PRETTY.get(method, method))
        ax.fill_between(xs, los, his, alpha=0.15)

    ax.set_xticks(xs)
    ax.set_xticklabels([("all" if k == "full" else k) for k in ks])
    ax.set_xlabel("Number of HPO terms available to the model")
    ax.set_ylabel("Recall@1 (%)")
    ax.set_title(f"RQ2: accuracy under incomplete presentation ({split})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"rq2_{split}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def make_table(collected, out_dir: str) -> str:
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{RQ2: Recall@1 (\%) as the number of available HPO terms per patient shrinks. "
        r"Values are means over independent truncation draws; the same case set is used at every "
        r"term count.}",
        r"\begin{tabular}{llrrrr}", r"\toprule",
    ]
    any_ks: List[str] = []
    for split, per_method in collected.items():
        any_ks = k_order({k for m in per_method.values() for k in m})
        break
    lines.append("Split & Method & " + " & ".join(("all" if k == "full" else f"k={k}") for k in any_ks) + r" \\")
    lines.append(r"\midrule")
    for split, per_method in collected.items():
        for method, points in sorted(per_method.items()):
            cells = []
            for k in any_ks:
                vals = points.get(k, [])
                cells.append(f"{sum(vals)/len(vals)*100:.1f}" if vals else "--")
            lines.append(f"{split.replace('_',' ')} & {PRETTY.get(method, method)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "rq2_table.tex")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rq2_json")
    ap.add_argument("--out-dir", default="results/figures")
    args = ap.parse_args()

    results = json.load(open(args.rq2_json))
    collected = collect(results)

    for split, per_method in collected.items():
        if not per_method:
            continue
        print(f"\n{split}")
        ks = k_order({k for m in per_method.values() for k in m})
        print("  " + "method".ljust(34) + "".join(("all" if k == "full" else f"k={k}").rjust(10) for k in ks))
        for method, points in sorted(per_method.items()):
            row = "  " + PRETTY.get(method, method).ljust(34)
            for k in ks:
                vals = points.get(k, [])
                row += (f"{sum(vals)/len(vals)*100:8.1f}%" if vals else "       --").rjust(10)
            print(row)
        print("  ->", make_plot(split, per_method, args.out_dir))

    print("\n->", make_table(collected, args.out_dir))


if __name__ == "__main__":
    main()
