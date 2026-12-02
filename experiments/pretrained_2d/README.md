# Pretrained 2D Spectrogram Transfer Learning + Gated Attention MIL

This follow-up experiment tests a transfer-learning architecture designed specifically for small-patient respiratory classification: a pretrained **MobileNetV3-Small** backbone on 3-channel **(40-band Log-Mel, $\Delta$, $\Delta^2$)** spectrograms, combined with **Gated Attention MIL** window pooling and **device-invariant spectral-tilt (random EQ) augmentation**.

## Why this architecture?

1. **Pretrained 2D backbone (`MobileNetV3-Small`, ImageNet weights):** Avoids learning low-level time-frequency filters from scratch on only 61 training patients. Early stages (`features[:4]`) are frozen; upper blocks fine-tune at `3e-4` while the MIL and classifier head train at `1e-3`.
2. **3-channel Log-Mel + $\Delta$ + $\Delta^2$ input:** Matches the 3-channel stem natively while exposing transient events (crackles/wheezes). First- and second-order temporal derivatives ($\Delta, \Delta^2$) are mathematically invariant to static stethoscope channel offsets.
3. **Device-invariant spectral-tilt augmentation:** Randomly perturbs the log-mel channel's linear frequency slope and gain during training to simulate different stethoscope frequency responses without stripping all static spectral cues.
4. **Gated Attention MIL (Ilse et al., 2018):** Learns per-window attention weights anchored to the duration prior so abnormal breath windows can dominate recording-level predictions.
5. **5-fold patient-stratified CV ensemble:** Uses all 61 official training patients (`39 COPD`, `12 Healthy`, `10 URTI`) without wasting minority patients in a tiny fixed validation split.

## Results

| Split | Recordings (Patients) | Macro-F1 | Accuracy | COPD recall | Healthy recall | URTI recall |
|---|---|---:|---:|---:|---:|---:|
| 5-fold OOF (all official train) | 478 (61) | **0.7262** | 95.2% | 433/444 (97.5%) | 14/18 (77.8%) | 8/16 (50.0%) |
| Official test | 373 (45) | **0.5353** | 87.7% | 315/349 (90.3%) | 10/17 (58.8%) | 2/7 (28.6%) |
| Unseen patients (`156`, `218` excluded) | 361 (43) | **0.5358** | 87.5% | 304/337 (90.2%) | 10/17 (58.8%) | 2/7 (28.6%) |

- Achieves the **highest 5-fold OOF macro-F1 (0.7262)** of any model in the repository and beats the scratch 40-band log-mel 2D CNN (`0.4988` → `0.5353`, +0.0365).
- Separates COPD vs. Non-COPD cleanly: only **1 of 17 Healthy** and **0 of 7 URTI** test recordings were misclassified as COPD.

## Figures

Run `python experiments/pretrained_2d/plot_results.py` to regenerate (`.svg` and `.png` under `results/figures/`):

![Pretrained MobileNetV3 MIL macro-F1 overview](results/figures/macro_f1.svg)

![Pretrained MobileNetV3 MIL official-test recall and confusion matrix](results/figures/recall_and_cm.svg)

![Pretrained MobileNetV3 MIL per-fold CV macro-F1](results/figures/cv_folds.svg)

## Reproduce

Requires the log-mel spectrogram cache from `experiments/cnn_2d/logmel_ablation.py` and `torchvision` + `pillow`:

```powershell
.\experiments\cnn_2d\.venv\Scripts\python experiments\pretrained_2d\train.py
python experiments\pretrained_2d\plot_results.py
```

Handoff files: [`results/logmel_delta_predictions.csv`](results/logmel_delta_predictions.csv) · [`results/logmel_delta_metrics.json`](results/logmel_delta_metrics.json)
