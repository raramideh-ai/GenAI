# Third-party inputs

The repository's MIT license covers the project code. Downloaded inputs and
upstream models carry their own terms.

- [AgenticRAGTracer](https://huggingface.co/datasets/YqjMartin/AgenticRAGTracer) lists CC BY 4.0.
- [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) lists CC BY-SA 3.0 and GFDL. The frozen candidate pool was derived from the two pinned WikiText Parquet files listed in its manifest.
- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) lists the Qwen Research License.
- [E5-base-v2](https://huggingface.co/intfloat/e5-base-v2) lists MIT.

The setup downloads dataset text from the upstream sources. The reference
score export contains question IDs, hop levels, policy names, EM, and F1.
The repository does not redistribute the original dataset text or raw traces.
