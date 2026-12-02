# Final model comparison

All three teammates complete this comparison after the six prediction files are ready. The [project README](../README.md) defines the disease labels, official split, and validation protocol.

## The story so far

1. **Why accuracy was misleading.** COPD accounts for 349 of 373 official test recordings. Predicting COPD every time scores 93.6% accuracy and zero recall for both Healthy and URTI. That gives the team a reason to report macro-F1 and show the correct counts for each diagnosis.
2. **What changing the features did.** With the same 2D CNN and equal class sampling, switching from CQCC to MFCC raised official macro-F1 from 0.2922 to 0.4111. CQCC missed every Healthy and URTI recording. MFCC recognized 7 of 17 Healthy recordings and 1 of 7 URTI recordings.
3. **What changing the training did.** The original MFCC model predicted URTI 70 times and was correct once. A training-side comparison favored gentler class balancing. Retraining with that sampler raised official macro-F1 to 0.5186. The updated model recognized 50 more COPD recordings and one more URTI recording, while Healthy stayed at 7/17. The seven URTI recordings came from four patients. [2D CNN experiment history](../experiments/cnn_2d/README.md#how-the-model-changed)
4. **What the team still needs to learn.** The forest will show how far recording summaries can go. The 1D CNN will test the value of timing. Once their predictions are available, compare errors on the same recordings and identify which diagnoses account for any performance difference. [Random Forest milestones](../experiments/random_forest/README.md#experiment-milestones) · [1D CNN milestones](../experiments/cnn_1d/README.md#experiment-milestones)

## Prediction handoff

Each model owner exports `results/cqcc_predictions.csv` and `results/mfcc_predictions.csv` under their own workspace. The directory identifies the model and the filename identifies the representation. Each file contains one row per eligible official test recording with this header:

```csv
recording_name,patient_id,true_diagnosis,predicted_diagnosis
```

Use the official recording name without the file extension. Use the exact diagnosis labels `COPD`, `Healthy`, and `URTI`. Include patients 156 and 218 in the exported files so the team can calculate both test views from the same predictions.

## Scoring

1. Check each file against the shared test recording list. Every expected recording must appear exactly once, and its patient ID and true diagnosis must match the official metadata.
2. Score all six files at recording level. Use the unweighted mean of the three class F1 scores (macro-F1) as the primary metric. Also report recall and the number of recordings and distinct patients for each diagnosis.
3. Fill in both test views below from the same predictions. For the unseen-patient view, exclude IDs 156 and 218. Each recall cell gives correct recordings divided by recordings of that diagnosis.

| Model | Features and training | Official macro-F1 | Official recall (COPD, Healthy, URTI) | Unseen macro-F1 | Unseen recall (COPD, Healthy, URTI) |
|---|---|---:|---|---:|---|
| Random Forest | CQCC, baseline (unweighted) | 0.3231 | 349/349, 0/17, 0/7 | 0.3228 | 337/337, 0/17, 0/7 |
| Random Forest | CQCC, patient-weighted 5-fold CV | **0.4435** | 349/349, 1/17, 1/7 | **0.4432** | 337/337, 1/17, 1/7 |
| Random Forest | MFCC, baseline (unweighted) | 0.3223 | 349/349, 0/17, 0/7 | 0.3219 | 337/337, 0/17, 0/7 |
| Random Forest | MFCC, patient-weighted 5-fold CV | 0.3231 | 349/349, 0/17, 0/7 | 0.3228 | 337/337, 0/17, 0/7 |
| 1D CNN | CQCC, square-root sampling | 0.5222 | 340/349, 7/17, 1/7 | 0.5275 | 330/337, 7/17, 1/7 |
| 1D CNN | MFCC, square-root sampling | 0.5463 | 336/349, 8/17, 2/7 | 0.5459 | 324/337, 8/17, 2/7 |
| 2D CNN | CQCC, equal sampling | 0.2922 | 288/349, 0/17, 0/7 | 0.2919 | 278/337, 0/17, 0/7 |
| 2D CNN | CQCC, square-root sampling (`v1`) | 0.5004 | 287/349, 8/17, 2/7 | 0.5007 | 277/337, 8/17, 2/7 |
| 2D CNN | CQCC, `v2` (CoordConv + stats pool + SpecAugment) | **0.5934** | 347/349, 10/17, 1/7 | **0.5933** | 335/337, 10/17, 1/7 |
| 2D CNN | CQCC, 5-fold `v2` ensemble (raw) | 0.5202 | 342/349, 9/17, 0/7 | 0.5200 | 330/337, 9/17, 0/7 |
| 2D CNN | MFCC, equal sampling | 0.4111 | 274/349, 7/17, 1/7 | 0.4142 | 265/337, 7/17, 1/7 |
| 2D CNN | MFCC, square-root sampling (`v1`) | 0.5186 | 324/349, 7/17, 2/7 | 0.5194 | 313/337, 7/17, 2/7 |
| 2D CNN | MFCC, `v2` (CoordConv + stats pool + SpecAugment) | 0.5310 | 337/349, 8/17, 1/7 | 0.5306 | 325/337, 8/17, 1/7 |
| 2D CNN | MFCC, 5-fold `v2` ensemble (raw) | **0.5887** | 334/349, 7/17, 4/7 | **0.5883** | 322/337, 7/17, 4/7 |
| Pretrained 2D MIL | Log-Mel + $\Delta$ + $\Delta^2$, MobileNetV3-Small 5-fold | 0.5353 | 315/349, 10/17, 2/7 | 0.5358 | 304/337, 10/17, 2/7 |

The official view covers 373 recordings from 45 patients, and the unseen view covers 361 recordings from 43 patients. Use the two equal-sampling 2D CNN rows to discuss feature choice, and the two MFCC rows to discuss sampling. [CQCC metrics](../experiments/cnn_2d/results/cqcc_metrics.json) · [Original MFCC metrics](../experiments/cnn_2d/results/mfcc_equal/mfcc_metrics.json) · [Updated MFCC metrics](../experiments/cnn_2d/results/mfcc_metrics.json)

## Comparison figures

Run `python comparison/plot_comparison.py` from the repository root to regenerate these charts (both `.svg` and `.png` are saved under `comparison/figures/`).

![Cross-model macro-F1 comparison](figures/all_models_macro_f1.svg)

![Per-class recall and macro-F1 heatmap across all models](figures/all_models_recall_heatmap.svg)

![Dataset class imbalance and stethoscope device confounding](figures/dataset_overview.svg)
