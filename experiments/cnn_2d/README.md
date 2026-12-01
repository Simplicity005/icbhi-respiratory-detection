# 2D CNN for respiratory disease classification

This experiment predicts **COPD**, **Healthy**, or **URTI** from a single lung recording. Two runs use the same network, training data, and checkpoint selection rule. One uses constant-Q cepstral coefficients (CQCC), the other mel-frequency cepstral coefficients (MFCC). Each input is a numeric coefficient-by-time matrix.

## How the model changed

1. **Initial experiment — equal class sampling.** We trained the same 2D CNN on CQCC and MFCC features. Each diagnosis received one-third of the sampling probability, divided evenly among patients with that diagnosis. We chose checkpoints by validation macro-F1. CQCC peaked at epoch 5 (0.4924) and MFCC at epoch 7 (0.5128). On the official test set, MFCC reached 0.4111 macro-F1. It predicted URTI for 70 recordings, with only one correct. The [original MFCC checkpoint, history, predictions, and metrics](results/mfcc_equal/) preserve this run for a comparison with CQCC under identical sampling.
2. **Training-side experiment — reduce repeated sampling of minority patients.** The fitting cohort contained 31 COPD, 10 Healthy, and 8 URTI patients. For MFCC we changed each diagnosis's sampling probability to be proportional to the square root of its patient count. The expected shares became approximately 48% COPD, 27% Healthy, and 25% URTI. Within each diagnosis, every patient still contributed equal expected weight regardless of recording count. We compared the two samplers for seven epochs per fit, using three identical patient-stratified folds (seed 42) within the 341 training recordings from 49 patients. Pooled out-of-fold macro-F1 rose from 0.3733 to 0.6131. Healthy recall fell from 8/15 to 6/15 while URTI recall rose from 8/13 to 9/13.
3. **Updated MFCC model — retrain and evaluate.** We adopted square-root sampling and retrained on the original 341 training recordings using the same features, architecture, optimizer, and validation rule as the initial run. Epoch 12 had the highest validation macro-F1 (0.5814). That checkpoint scored **0.5186 on the official test set** and **0.5194 on the unseen-patient subset**. The 0.6131 above comes from the training-side folds. The official test set had already been evaluated during the initial experiment, so this is a comparison on the same benchmark.

## Results

![Macro-F1 on official and unseen-patient recordings for CQCC, MFCC, and an always-COPD baseline.](results/figures/macro_f1.svg)

![Official test recall by diagnosis. Updated MFCC identified seven Healthy and two URTI recordings. CQCC identified zero in both groups.](results/figures/diagnosis_recall.svg)

The [validation curve](results/figures/validation.svg) shows how macro-F1 changed during training. The outlined points mark the selected checkpoints. To regenerate all three graphs from the saved metrics and histories, run `python plot_results.py` from this directory with Matplotlib installed.

| Test recordings | Features | Macro-F1 | COPD recall | Healthy recall | URTI recall |
|---|---|---:|---:|---:|---:|
| Official, 373 recordings from 45 patients | CQCC | 0.2922 | 288/349 | 0/17 | 0/7 |
| Official, 373 recordings from 45 patients | MFCC, original | 0.4111 | 274/349 | 7/17 | 1/7 |
| Official, 373 recordings from 45 patients | MFCC, updated | **0.5186** | 324/349 | 7/17 | 2/7 |
| Unseen, 361 recordings from 43 patients | CQCC | 0.2919 | 278/337 | 0/17 | 0/7 |
| Unseen, 361 recordings from 43 patients | MFCC, original | 0.4142 | 265/337 | 7/17 | 1/7 |
| Unseen, 361 recordings from 43 patients | MFCC, updated | **0.5194** | 313/337 | 7/17 | 2/7 |

Official-test accuracy rose from 75.6% to 89.3% for MFCC. Always predicting COPD gives 93.6% accuracy and only 0.3223 macro-F1. The updated model predicted URTI 33 times, with two correct. Validation contained only two patients in each minority class, and the seven URTI test recordings came from four patients.

The team comparison can import the [CQCC predictions](results/cqcc_predictions.csv) and [MFCC predictions](results/mfcc_predictions.csv). The [CQCC metrics](results/cqcc_metrics.json) and [MFCC metrics](results/mfcc_metrics.json) include the confusion matrices and patient counts. The [results directory](results/) also contains the trained checkpoints and per-epoch histories.

## Reproduce the runs

Run these PowerShell commands from `experiments/cnn_2d` using Python 3.12. The default audio directory is `../ICBHI_final_database/ICBHI_final_database/` relative to the **repository root**. If the WAVs are elsewhere, pass `--audio-dir <directory>` to both cohort and feature extraction commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python cohort.py
.\.venv\Scripts\python features.py
.\.venv\Scripts\python train.py cqcc
.\.venv\Scripts\python train.py mfcc
.\.venv\Scripts\python evaluate.py cqcc
.\.venv\Scripts\python evaluate.py mfcc
```

To classify a single WAV with a saved checkpoint, run `.\.venv\Scripts\python evaluate.py mfcc --audio "path\to\recording.wav"`. Substitute `cqcc` to use the other model. This path reads the WAV directly and uses the normalization statistics stored with the selected checkpoint.

Use `mfcc_equal` in place of `mfcc` in the training and evaluation commands to reproduce the original equal-class run under `results/mfcc_equal/`. The default `mfcc` argument selects the updated model and writes the standard team handoff files under `results/`.

## Handoff to the other model owners

[recordings.csv](recordings.csv) contains the official recording ID, local WAV filename, patient ID, diagnosis, official split, and experimental partition. Both feature runs use this manifest. The validation patients were sampled separately within each diagnosis from official training patients using seed 42 and a 20% target. Team members can reuse this exact partition and the matrices from [features.py](features.py) to align the three model comparisons.

| Partition | COPD recordings (patients) | Healthy recordings (patients) | URTI recordings (patients) |
|---|---:|---:|---:|
| Training | 313 (31) | 15 (10) | 13 (8) |
| Validation | 131 (8) | 3 (2) | 3 (2) |
| Official test | 349 (27) | 17 (14) | 7 (4) |

## Features and model

- **Audio.** Average the channels, resample to 4,000 Hz with SoXR HQ, subtract the recording mean, and peak-normalize. Use the whole recording with a hop of 128 samples (32 ms). Both transforms retain coefficients 0 through 19.
- **CQCC.** Compute a constant-Q transform from 62.5 Hz with 24 bins per octave and 120 bins. Take the natural logarithm of power with a floor of `1e-10`, interpolate each frame onto 257 equally spaced frequency points, and apply an orthonormal type-II DCT.
- **MFCC.** Use a centered 256-sample Hann-window STFT and 40 Slaney mel bands over the same frequency range. Apply the same log-power floor and DCT. Each cached file holds both frame-level matrices in float32.
- **Recording input.** Standardize each coefficient using its mean and standard deviation over training frames. Split into 128-frame windows. The last window ends at the final frame and may overlap the previous window. Weight it by the fraction of newly covered frames. For recordings shorter than one window, repeat the final frame to fill it.
- **Architecture.** Each window has shape `1 × 20 × 128`. Three 3 × 3 convolutions use 12, 24, and 32 channels with GroupNorm and ReLU. The first two blocks use 2 × 2 max pooling. Adaptive average pooling to 2 × 2 produces 128 values per window. A duration-weighted average combines the window embeddings, followed by dropout (0.2) and a three-class linear head. The loss receives one prediction per recording.
- **Training.** Use CPU PyTorch, seed 42, and batches of 12 recordings. Sample 341 recordings with replacement per epoch. A recording's weight is proportional to `1 / (patient_recordings × class_patients^exponent)`, counting only the fitting partition. The exponent is 1 for CQCC and original MFCC, and 0.5 for updated MFCC. Optimize cross-entropy using AdamW (learning rate and weight decay both 0.001). Keep the first checkpoint with the highest validation macro-F1. Stop after six epochs without improvement or 25 epochs total. Evaluate the selected checkpoint directly.

The [shared comparison](../../comparison/README.md) uses one prediction per recording. The unseen-patient view removes the 12 test recordings from patients 156 and 218 who also appear in training.
