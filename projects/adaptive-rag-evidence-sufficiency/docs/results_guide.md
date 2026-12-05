# Analysis and figure guide

Run `python main.py --stage analyze` after full results are available; `--stage visualize` generates PNG/SVG pairs from the **same JSONL file**. `statistics.json` reports overall and per-hop EM/F1, retrieval/LLM calls, token counts, latency mean/median/P95 and parse-failure rates. Paired confidence intervals estimate differences in **means**; exact McNemar tests matched EM outcomes. Wilcoxon output is exploratory, particularly for tied discrete retrieval counts. Report sample size, configuration/corpus fingerprint and uncertainty, not a p-value alone.

Figures: 01 accuracy, 02 accuracy versus retrieval effort, 03 by hop, 04 paired F1 confidence intervals, 05 latency distributions, 06 paired EM outcomes, 07 retrieval distribution, 08 descriptive stability (when enough observations). The 08 nested samples are not independent replications. PNG is sized for slides; SVG allows scalable figures. `figures_manifest.json` ties assets to the source JSONL SHA256.

`failure_review.csv` prioritizes Baseline-correct/Sufficiency-wrong disagreements, then reverse disagreements. The human reviewer manually fills `human_failure_category` and `human_notes`. **Do not** label these groups as fully explained failure causes without trace review.
