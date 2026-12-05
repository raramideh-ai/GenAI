# Adaptive RAG Evidence Sufficiency

Group 14 evaluates whether explicit evidence-sufficiency checking helps multi-hop
question answering. The final experiment compares Baseline, Sufficiency, and a retrieval-count-matched
control on 389 primary questions and 84 four-hop stress questions.

## Quick start from a fresh clone

Use Git and an existing Python 3 installation. Open Command Prompt, PowerShell,
or a terminal. From the folder where you want the clone, run:

```sh
git clone https://github.com/raramideh-ai/GenAI.git
cd GenAI/projects/adaptive-rag-evidence-sufficiency
python verify_reference_scores.py
```

If you already cloned with GitHub Desktop, open a terminal in the project
folder and run only the last command. On Windows, if `python` is unavailable,
try `py -3 verify_reference_scores.py`. You can also run the script with the
full path to Python from an existing installation. For example, in Command
Prompt, use `"%USERPROFILE%\miniconda3\python.exe" verify_reference_scores.py`
if Miniconda is installed in your user folder.

## What the CPU check verifies

The command needs no extra packages or GPU. It reads the included [reference scores](reference/v6_scores.csv).
It recalculates Exact Match (EM) and mean F1 for the original run, including
primary exact-match counts of 95/389 for Baseline, 74/389 for Sufficiency,
and 102/389 for the retrieval-matched control. It checks the saved scores
without generating new answers or independently rescoring answer text.

## Reproduce the final experiment

Use the project folder from the quick start above. The setup command fetches the benchmark and WikiText from pinned public
sources. It checks every prepared file against the original SHA-256 before the
runner uses it. It stops if the files differ.

Use a fresh Google Colab T4 GPU runtime for inference. The recorded environment
used Python 3.13.16, Torch 2.14.1+cu130, and CUDA 13.0. The requirements file below
pins the recorded inference and data-preparation libraries and leaves Torch to the runtime. Record
your versions if they differ. See [the environment record](checkpoint_environment.txt)
and [the original Colab freeze](checkpoint_requirements.txt). Hugging Face model
downloads require network access.

```sh
python -m pip install -r requirements-v6.txt
python prepare_public_inputs.py
python -m unittest discover -s tests -v
python run_experiments.py --config config/final_v6.yaml --dry-run
python -u run_experiments.py --config config/final_v6.yaml
```

The recorded run passed 34 tests. Preflight should show 313 two-hop, 76 three-hop,
and 84 four-hop questions and 810 corpus documents. The full run writes 1,419 rows
to `results/final_v6/results.jsonl`. The original T4 run took about 1.52 hours.
Use a fresh checkout for another run. The final run disables resume, and the
[Colab notebook](notebooks/Run_Adaptive_RAG_V6.ipynb) checks for existing results.

The configuration pins Qwen and seed 42. The original E5 revision was unrecorded
in the checkpoint. Exact new inference parity with the report has not been
established. The saved run provides the reference for reproducing the published
analysis.

## Regenerate figures from a fresh inference run

After inference finishes, run the three analysis commands below. They read the
results and inputs from the current project folder.

```sh
python -X utf8 final_analysis/analyze_final.py --scope primary --output final_analysis/reproduced/primary
python -X utf8 final_analysis/analyze_final.py --scope stress --output final_analysis/reproduced/stress
python -X utf8 final_analysis/analyze_final.py --scope all --output final_analysis/reproduced/all
```

## Optional replay from an existing checkpoint

If you already have the original checkpoint, you can regenerate the original
figures on CPU by restoring the checked reference rows, manifests, and inputs
in a separate fresh checkout. The public workflows above do not require it.

```sh
python -m pip install numpy==2.4.6 scipy==1.16.3 matplotlib==3.10.0
python restore_checkpoint.py /path/to/Adaptive_RAG_V6_PostFinal_Checkpoint.zip --reference
python -X utf8 final_analysis/analyze_final.py --scope primary --output final_analysis/reproduced/primary
python -X utf8 final_analysis/analyze_final.py --scope stress --output final_analysis/reproduced/stress
python -X utf8 final_analysis/analyze_final.py --scope all --output final_analysis/reproduced/all
```

Primary exact-match counts are 95/389 for Baseline, 74/389 for Sufficiency, and
102/389 for the matched control. Treat the four-hop results as a separate stress
test because those questions had potential historical exposure.

The final run uses the checked-in V5.1.1 manifest to verify primary question
membership and source hashes. File names and paths containing `v6` or `V6`
identify this same final experiment in the scripts and saved artifacts.
[Final experiment protocol](docs/V6_EXECUTION.md) ·
[Third-party inputs and licenses](docs/third-party.md) ·
[Historical V4 README](docs/V4_README.md)
