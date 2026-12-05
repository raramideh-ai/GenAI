# Execution guide (authoritative)

## Colab setup

1. Choose Runtime > Change runtime type > T4 GPU. Colab may not allocate a GPU; `main.py` checks and stops safely.
2. Upload and extract the ZIP to `/content/adaptive_rag_v4`; enter the `adaptive_rag_unified` project directory.
3. Run `%pip install -r requirements.txt` in a notebook cell; restart the runtime if Colab requests it; return to the project directory.
4. Run `python -m unittest discover -s tests -v` (CPU-only tests). Do not start a full run if tests fail.

## One-command end-to-end

`python -u main.py --mode full`

This handles environment checks, preparation, corpus validation, a 3-question GPU smoke run, the final three-agent evaluation, statistics, figures and export. It does not run old experiments or optional CoT/4-hop. Logs appear in `logs/` and output manifests in `results/`.

## One stage at a time

```
python -u main.py --stage verify
python -u main.py --stage prepare
python -u main.py --stage preflight
python -u main.py --stage smoke
python -u main.py --stage experiment --config config/trial.yaml
python -u main.py --stage experiment --config config/experiment_60.yaml
python -u main.py --stage experiment --config config/experiment_150.yaml
python -u main.py --stage experiment --config config/cot_optional.yaml
python -u main.py --stage experiment --config config/stress_4hop.yaml
python -u main.py --stage experiment --config config/final.yaml
python -u main.py --stage analyze --config config/final.yaml
python -u main.py --stage visualize --config config/final.yaml
python -u main.py --stage export --config config/final.yaml
```

`python -u main.py --mode all --include-cot --include-4hop` runs both development reconstructions plus both optional runs before the final comparison.

## Resuming, monitoring and stopping

The runner logs continuously; GPU is sampled approximately every 30 seconds while inference runs. Completed paired records are not rerun. Do not run two copies of the same experiment simultaneously. An incomplete last JSONL line is detected and rejected instead of silently discarded. The runner terminates download/setup subprocesses on timeout, joins its monitor thread, and surfaces nonzero exit codes with logs. **No fixed timeout is imposed on healthy long-running GPU experiments.**

The distractor generator verifies and reuses the existing candidate pool and terminates upon completion. Do not delete a frozen candidate JSON/manifest while results from it are being resumed.

## Common errors

- `BuilderConfig ... not found`: Use the v4 Parquet-based generator; never call `load_dataset('Salesforce/wikitext','wikitext-103-raw-v1')`.
- `Only 83 distractors`: Run `python main.py --stage prepare`; verify the external frozen pool exists and manifests match.
- CUDA not available: enable T4 in Colab; `torch.cuda.is_available()` is a *capability* check, not proof of model placement. The smoke logs print `E5 device=cuda` and the Qwen device map.
- `Results file not found`: look under `results/<name in YAML>/results.jsonl`, not a guessed folder.
- Colab interrupt: restart the same runner command for safe resumption; back up `results/` and `data/` to persistent storage.
- Setup request times out: preserve any prior frozen artifacts and inspect `logs/prepare.log`. Do not regenerate without provenance review.

## Final paper checklist

Confirm CoT original invalid claim removed; original parse failures recovered from historical valid traces; FAISS wording corrected; 3-vs-5 retrieval budget difference disclosed; overlap in 50/60/150 acknowledged; changed held-out allocation explained; manually label 50–60 failure traces; verify per-hop and paired statistics; complete [contributions template](contributions.md).
