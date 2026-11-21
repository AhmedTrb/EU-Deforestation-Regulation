---
name: evaluate-detector
description: Evaluate one or more change detectors with spatial splits and produce the standard metrics table. Use whenever reporting results, comparing methods, or tuning thresholds.
---

# Evaluating detectors

## Rules
- Split spatially: by AOI (train AOI vs test AOI) or by 5 km grid blocks. Never random plots.
- Use hand-checked labels (`*_checked.csv`) for final numbers; weak labels only for training.
- Always include the `threshold` baseline in the same table.

## Metrics per method and per AOI
- Precision, recall, F1 at the chosen threshold
- False-positive rate at 90% recall
- PR-AUC
- Brier score and a reliability plot (for confidence calibration)
- Change-date error in days (median absolute) for true positives
- Share of plots auto-decided (not routed to `review`) at 95% precision

## Output
Write `data/results/{run_id}/metrics.csv`, `reliability.png`, `pr_curve.png`, and append a
row per method to `docs/RESULTS.md` with run_id, date, config path, and the key numbers.
Finish with 3-5 plain sentences interpreting the results (what improved, what failed, why).
