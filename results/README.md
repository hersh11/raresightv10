# results/

Empty on purpose. `scripts/03_run_full_evaluation.sh` writes here:

- `full_run.json` — summary metrics (recall@1/5/10, MRR, each with a
  bootstrap 95% CI as `[point, lo, hi]`) for both baselines and all 3
  RareSight ablations, on both `seen_test` and `unseen_test`, plus a
  paired-bootstrap significance test (full RareSight vs. the stronger
  baseline). This is the file to send back — it's what the paper's
  Results section gets filled in from.
- `full_run_with_rankings.json` — the same, plus every individual case's
  full predicted ranking and gold label, for error analysis.
- `finetuned_llm.json` — top-1 accuracy on seen_test/unseen_test from
  `scripts/04_finetuned_llm_baseline.sh`, if you ran it.
