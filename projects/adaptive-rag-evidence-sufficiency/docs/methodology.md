# Methodology

The paired primary study evaluates baseline, evidence sufficiency and the retrieval-count-matched control on identical held-out **2-hop and 3-hop** questions. A fixed configuration uses Qwen2.5-3B-Instruct, E5-base-v2, max three retrieval calls, top-k two, deterministic generation, seed 42, 200 selected distractors, document truncation to 1600 characters and an evidence window of at most six documents. All agents are forced to retrieve initially; at the call ceiling, they must generate an answer. Original 50/60/150 evaluations were overlapping development studies. Additional exposed questions are excluded in the frozen final split.

Gold support documents are deliberately present in the retrieval corpus. This tests multi-step behavior under gold-present retrieval; it is **not** a blind open-corpus benchmark. The retriever uses normalized E5 query/passage vectors with exact inner-product scoring in NumPy; no FAISS index. WikiText distractors change the corpus distribution compared with older development runs.

Retrieval-matched control is assigned the sufficiency arm's observed retrieval **count** per question but independently generates subsequent queries. It does not receive its sibling's answer, documents, or decisions. The comparison isolates retrieval quantity only imperfectly: query content, LLM call patterns, and evidence vary. Do not claim proof of unique causal impact.

EM and token F1 normalize punctuation and articles and accept alternate gold answers. Exact McNemar compares paired binary EM; paired percentile bootstrap quantifies mean F1 and efficiency differences with 10,000 replicates; Wilcoxon is exploratory when assumptions permit. Non-significance is not equivalence. Report 2/3-hop separately and combined, with 4-hop separately as a stress test. Optional CoT must use its actual configured prompt; the historical overwritten CoT result is invalid evidence.

Human-review failure categories: premature stopping, unnecessary retrieval, harmful over-retrieval, query drift, retrieval failure, reasoning failure, parse error, other. Automated disagreement grouping is *not* itself a causal classification.
