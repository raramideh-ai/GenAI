# Adaptive RAG — Reproducible Evidence-Sufficiency Evaluation (v4)

**Research question:** Does explicit evidence-sufficiency checking improve multi-hop QA enough to justify the extra retrieval effort? Compare **Baseline**, **Sufficiency**, and the **retrieval-count-matched control** on identical held-out 2/3-hop questions. Separate 4-hop stress testing and optional clean CoT ablation.

**Start here:** [Execution guide](execution_guide.md) · [Methodology](methodology.md) · [Reproducibility](reproducibility.md) · [Results interpretation](results_guide.md) · [Decision log](decisions.md).

## Historical Colab workflow

The commands below describe the original V4 package. For the supported workflow,
follow the [final experiment quick start](../README.md).

Enable T4 GPU from *Runtime > Change runtime type*. Extract this ZIP and open its folder in Colab. Install dependencies and restart the runtime if prompted:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -u main.py --mode full
```

The original V4 package included the Colab notebook `notebooks/Run_Adaptive_RAG.ipynb`. `--mode full` prepares frozen data, validates the 200-distractor corpus, smoke-tests GPU inference, executes the three-agent held-out run, analyzes it, exports figures, and packages results. Existing valid results are resumed; preparation and GPU-monitoring subprocesses terminate automatically.

### Select individual stages

```bash
python main.py --stage verify
python main.py --stage prepare
python main.py --stage preflight
python main.py --stage smoke
python main.py --stage experiment --config config/experiment_60.yaml
python main.py --stage experiment --config config/experiment_150.yaml
python main.py --stage experiment --config config/cot_optional.yaml
python main.py --stage experiment --config config/stress_4hop.yaml
python main.py --stage experiment --config config/final.yaml
python main.py --stage analyze
python main.py --stage visualize
python main.py --stage export
```

`python -u main.py --mode all` also runs both historical-development reconstructions; optional CoT/4-hop require `--include-cot` / `--include-4hop`. Historical and optional runs are **not** required for `--mode full`.

## Scientific protocol

- 3 maximum retrieval calls, top-k=2, seed=42, 200 unique distractors.
- Frozen 2/3-hop final questions exclude the first 80/35 questions (by original seeded shuffle) exposed in development; the original 40/10 trial is also covered by this exclusion.
- Historical 50/60/150 files are *development history*, overlapping and **not independent replications**. The reconstructions with 3 calls are *not exact reproductions* of older 5-call runs.
- 4-hop is a separate stress test, never included in primary results. CoT in the original large notebook was overwritten; do not claim that historical run measures CoT benefit.
- E5 `query:` and `passage:` embeddings normalized; cosine-equivalent exact dot product, **not FAISS**. The retrieval corpus deliberately contains supporting documents (gold-present evaluation), not blind open-corpus retrieval.
- Matched control learns the sufficiency arm's **retrieval count only**; its search queries are independently generated. This is a budget-matched diagnostic, not a perfect causal isolation of retrieved context.
- External WikiText-103 *candidate passages* (from pinned Parquet files) are frozen with a SHA256 manifest. Different corpus construction from development runs means cross-run comparisons must be qualified.

## Outputs

- `results/<run_name>/results.jsonl`, `run_manifest.json`, `corpus_sha256.json`, `split_manifest.json`
- `statistics.json` (overall, by hop, paired bootstrap CIs, exact McNemar, exploratory Wilcoxon)
- `failure_review.csv` (prioritized ~60 traces with manual labels blank)
- `figures/*.png`, `*.svg`, `figures_manifest.json`; `exports/<run_name>.zip`

## Limitations and release status

The full Qwen + E5 download, external WikiText download and Colab T4 inference require running the Colab smoke and full protocol. Offline syntax/tests **do not establish end-to-end GPU validation**. Data licensing and answer overlap screening must be reviewed before publicly distributing data or making strong causal claims. Public code is MIT-licensed; external data and original notebooks retain their own rights. If the source dataset/model upstream changes, do not silently claim byte-identical reproduction unless versions/hashes match.

## V5 corrective protocol
See [V5 execution and limitations](V5_EXECUTION.md). Do not use legacy all-mode for the corrective run.
