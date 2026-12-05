# Reproducibility protocol

Source JSONL files are frozen locally by hop. `run_manifest.json` captures selected hashed question IDs, config and source file SHA256, plus prompts SHA256. `corpus_sha256.json` and the external candidate manifest capture retrieval data fingerprints. Result rows include config/corpus hashes and complete per-agent trace and efficiency measurements; unsafe mixed resumption is rejected.

Source datasets may change upstream; preserve `data/`, its manifest, config YAML, logs and output JSONL. Record `pip freeze`, torch/CUDA version and Colab GPU type. This code does **not** hard-pin model hub commit IDs for E5/Qwen; for rigorous byte-identical reruns, archive resolved model snapshots or add validated revision pins before starting the main study. Avoid changing the model, prompts, decoder, corpus or budget after inspecting final test performance.

The external WikiText candidate file is frozen once. `build_distractors.py` reads pinned Parquet files rather than a named dataset builder configuration, which failed in a previous Colab environment. Hash validation prevents unintended regeneration. The final experiment selects exactly 200 unique non-gold passages. Exact overlap detection does not imply semantic answer-leakage screening; perform spot checks and document limitations.

All runs are intended to run single-process on the Colab T4; batching LLM inference and concurrent jobs are deliberately not enabled to avoid changing experiment behavior. Automatic GPU monitoring stops with the worker process. No data or model files should be checked into Git without licensing review.
