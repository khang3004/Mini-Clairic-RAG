# Cost-Sensitive Bayes Threshold on Validation Calibration

Anti-hallucination RAG penalizes hallucinating on an unanswerable query more heavily than abstaining on an answerable one. `src/training/calibrate.py` fits scalar temperature `T > 0` via L-BFGS minimizing NLL on `val.jsonl`, then sweeps `tau` in `[0.05, 0.95]` to minimize expected asymmetric risk `C_hallucination * P(pred_ans, null) + C_false_abstain * P(pred_null, ans)` with `C_hallucination = 2.0` and `C_false_abstain = 1.0`.

## Consequences

- Both `T` and `tau*` are frozen in `results/calibration.json` before `test.jsonl` is touched.
- `val` Abstention-F1, SQuAD-F1, and the closed-form theoretical cutoff `C_abs / (C_hall + C_abs) = 0.333` are also logged for transparency in the ACL paper.
