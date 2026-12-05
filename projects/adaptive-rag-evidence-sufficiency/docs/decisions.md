# Decision log

| ID | Decision | Reason | Status |
|---|---|---|---|
| D-001 | Max 3 retrieval calls, top-k 2, seed 42 | Shared final study protocol | Frozen |
| D-002 | Keep 4-hop stress test separate | Avoid mixing floor-effect difficulty with primary questions | Frozen |
| D-003 | Primary metrics EM/F1, exact McNemar, paired bootstrap | Paired accuracy and efficiency | Frozen |
| D-004 | Visualization module with PNG/SVG | Reusable academic figures | Implemented |
| D-005 | CI, README, source provenance, repo hygiene | GitHub reproducibility | Implemented |
| D-006 | Preserve invalid historical CoT as archival and add optional clean CoT | Avoid false ablation claim | Implemented |
| D-007 | Frozen external 200-distractor pool | Full final gold-present corpus lacked sufficient unused source docs | Implemented; quality review pending |
| D-008 | One CLI supporting stages and full execution | Colab reliability and repeatability | Implemented |
| D-009 | Manual review template and report correction checklist | Interpret mechanism without automated overclaims | Implemented; human review pending |
