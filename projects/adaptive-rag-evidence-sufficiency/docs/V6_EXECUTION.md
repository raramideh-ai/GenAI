# Final experiment protocol

Follow the [quick start](../README.md) from the project folder. Prepare the
exact inputs from the pinned public datasets. Then run the offline
tests and a preflight with `config/final_v6.yaml`. The expected allocation is
313 two-hop, 76 three-hop, and 84 four-hop questions. The shared corpus has
610 gold documents and 200 distractors.

The final experiment reran all 473 questions under each of the three policies because adding
four-hop documents changed retrieval competition for the primary questions.
All 84 four-hop questions had potential historical exposure. Use the 389
two- and three-hop questions for the primary comparison and the four-hop
results for the stress comparison. Each scope has its own Holm family of
three exact-match contrasts and nominal paired stratified bootstrap intervals.

The final run disables resume. If an inference run stops, preserve its output outside
`results/final_v6` before restarting. To verify the reference run, use the
separate CPU analysis workflow in the quick start. Use unique output paths
for each analysis scope. The generated CSVs contain automated trace
indicators. The manually reviewed cases are described in the report.
