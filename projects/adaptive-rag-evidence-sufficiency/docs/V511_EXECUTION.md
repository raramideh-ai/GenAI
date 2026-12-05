# V5.1.1 corrective patch
Use the existing project root and data/cache. Overlay the patch ZIP there (not in a nested directory), or use the full ZIP in a fresh directory and copy original data/cache. Keep V5 development results untouched. New config names create separate output directories. No model, retrieval, sampling or scoring changes; only shared forced-answer prompt and parser, plus diagnostic counters. The explicit insufficient-evidence response is permitted only when no answer can be inferred; it is scored normally. Bare-answer detection is heuristic (12 words maximum, no obvious explanatory markers); ambiguous responses are retained verbatim and flagged. No gold-answer extraction, retries, or extra calls. The same rules apply to all arms.

1. `python -m unittest discover -s tests -v` (32 tests passed offline during construction).
2. `python run_experiments.py --config config/final_v511.yaml --download --dry-run` (must pass frozen source/ID/corpus checks).
3. `python -u run_experiments.py --config config/dev_v511.yaml --download` (same 15 development IDs, 45 evaluations). Save stdout and stderr. No final inference yet.
4. Send all files in `results/development_v511/` and the experiment log. Review forced-answer formats, decision/query failures, matched counts, unique evidence, raw outputs, and independent scores. Do not select the patch based on accuracy direction. Freeze after review; residual failures may be reported rather than repeatedly tuning.
5. Only after review: `python -u run_experiments.py --config config/final_v511.yaml --download`.
6. `python validate_research.py --results results/final_corrective_v511 --output audit_corrective_v511 --data-dir data`.

The final rerun is a corrective follow-up on previously inspected questions, not a new unseen test. GPU effectiveness is unverified. Historical V4 results and V5 pilot remain distinct. The final preflight was not executed here because original dataset files are not bundled.
