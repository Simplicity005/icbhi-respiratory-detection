# Person 1 · Random Forest

Determine how well a Random Forest can predict the patient diagnosis from a recording summarized into a single feature vector.

1. Start with the recording list, validation patients, and frame-level features agreed in the [shared protocol](../../README.md#shared-experiment-protocol).
2. For each recording, calculate the mean and standard deviation of each CQCC coefficient over valid frames. Repeat independently for MFCC. Each representation gives one fixed-length row per recording.
3. Train and validate one Random Forest per representation using the same tuning procedure. Use only acoustic summaries as predictors. Patient IDs and filenames identify examples and splits.
4. Keep the code and run settings here. Document the pooling rule, forest settings, seed, and command or notebook needed to reproduce both runs.

Deliver `results/cqcc_predictions.csv` and `results/mfcc_predictions.csv` following the [comparison handoff](../../comparison/README.md#prediction-handoff).
