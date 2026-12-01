# Final model comparison

All three teammates complete this comparison after the six prediction files are ready. The [project README](../README.md) defines the disease labels, official split, and validation protocol.

## Prediction handoff

Each model owner exports `results/cqcc_predictions.csv` and `results/mfcc_predictions.csv` under their own workspace. The directory identifies the model and the filename identifies the representation. Each file contains one row per eligible official test recording with this header:

```csv
recording_name,patient_id,true_diagnosis,predicted_diagnosis
```

Use the official recording name without the file extension. Use the exact diagnosis labels `COPD`, `Healthy`, and `URTI`. Include patients 156 and 218 in the exported files so the team can calculate both test views from the same predictions.

## Scoring

1. Check each file against the shared test recording list. Every expected recording must appear exactly once, and its patient ID and true diagnosis must match the official metadata.
2. Score all six files at recording level. Use the unweighted mean of the three class F1 scores (macro-F1) as the primary metric. Also report recall and the number of recordings and distinct patients for each diagnosis.
3. Fill in the table below for the official test set. Repeat it for unseen patients by filtering out IDs 156 and 218. Use the same prediction files and class order for both views.

| Model | Features | Macro-F1 | COPD recall | Healthy recall | URTI recall |
|---|---|---:|---:|---:|---:|
| Random Forest | CQCC | — | — | — | — |
| Random Forest | MFCC | — | — | — | — |
| 1D CNN | CQCC | — | — | — | — |
| 1D CNN | MFCC | — | — | — | — |
| 2D CNN | CQCC | — | — | — | — |
| 2D CNN | MFCC | — | — | — | — |

Dashes indicate pending results. Compare CQCC with MFCC within each model, then compare architectures while holding the feature type fixed. Discuss which diagnoses account for the differences and how much evidence the patient counts provide.
