# Person 1 · Random Forest

Determine how well a Random Forest can predict the patient diagnosis from a recording summarized into a single feature vector.

## Experiment milestones

**Earlier work.** A Random Forest achieved 0.7664 test macro-F1 in the project's earlier seven-class experiment combining three datasets. The cohort, target labels, and split differ from the current ICBHI experiment. Its score belongs to that earlier study. [Earlier benchmark](../../reports/disease_benchmark_results.csv)

The two recording-level runs use the same feature extraction and patient split
as the CNNs.

| Features | Class weighting | Validation macro-F1 | Validation recall (COPD, Healthy, URTI) |
|---|---|---:|---|
| CQCC | None | 0.4579 | 129/131, 1/3, 0/3 |
| CQCC | Balanced | 0.3271 | 131/131, 0/3, 0/3 |
| MFCC | None | 0.3259 | 131/131, 0/3, 0/3 |
| MFCC | Balanced | 0.3259 | 131/131, 0/3, 0/3 |

Both unweighted runs were selected. Weighting removed the CQCC baseline's one
correct Healthy prediction and left all MFCC validation predictions unchanged.
Three validation recordings per minority class limit what this comparison can
show about class weighting.

## Test results

| Features | Official macro-F1 | Official recall (COPD, Healthy, URTI) | Unseen macro-F1 | Unseen recall (COPD, Healthy, URTI) |
|---|---:|---|---:|---|
| [CQCC](results/cqcc_predictions.csv) | 0.3231 | 349/349, 0/17, 0/7 | 0.3228 | 337/337, 0/17, 0/7 |
| [MFCC](results/mfcc_predictions.csv) | 0.3223 | 349/349, 0/17, 0/7 | 0.3219 | 337/337, 0/17, 0/7 |

The MFCC forest predicted COPD for all 373 test recordings. The CQCC forest
also favored COPD, with its only two URTI predictions coming from Healthy
recordings. Neither forest correctly identified any Healthy or URTI test
recording. The official view has 373 recordings from 45 patients. The unseen
view has 361 recordings from 43 patients after excluding patients 156 and 218.
The full confusion matrices and class counts are in the [CQCC metrics](results/cqcc_metrics.json)
and [MFCC metrics](results/mfcc_metrics.json).

## Implementation and handoff

1. Start with the recording list, validation patients, and frame-level features agreed in the [shared protocol](../../README.md#shared-experiment-protocol).
2. For each recording, calculate the mean and standard deviation of each CQCC coefficient over valid frames. Repeat independently for MFCC. Each representation gives one fixed-length row per recording.
3. Train and validate one Random Forest per representation using the same tuning procedure. Use only acoustic summaries as predictors. Patient IDs and filenames identify examples and splits.
4. Keep the code and run settings here. Document the pooling rule, forest settings, seed, and command or notebook needed to reproduce both runs.

Deliver `results/cqcc_predictions.csv` and `results/mfcc_predictions.csv` following the [comparison handoff](../../comparison/README.md#prediction-handoff).

## Reproduce both runs

From the repository root, install the experiment dependencies in a Python 3.12 environment and run:

```sh
python -m pip install -r experiments/random_forest/requirements.txt
python -m experiments.random_forest.train
```

The default audio directory is `ICBHI_final_database/` in the repository. Use
`--audio-dir /path/to/ICBHI_final_database` if you downloaded the WAVs separately.
The script uses the shared [recording manifest](../cnn_2d/recordings.csv) and
[CNN feature extractor](../cnn_1d/features.py). It resamples mono audio to 4 kHz,
uses a 128-sample hop, and extracts 20 coefficients per feature type. The mean
and population standard deviation of each coefficient across the full recording
give 40 inputs per forest. Patient IDs, filenames, and diagnosis labels are
excluded from the inputs.

Both feature types use 300 trees and seed 42. The validation comparison uses 341
training recordings and 137 validation recordings with disjoint patients. The
higher validation macro-F1 determines whether to use class weighting for each
representation, with ties going to the unweighted baseline. The selected forest
is refit on all 478 official training recordings before scoring. The script
writes the predictions and metrics for both test views under `results/`.
