# Person 3 · 2D CNN

Test whether filters spanning neighboring coefficients and time frames help predict the patient diagnosis.

1. Use the recording list, validation patients, and frame-level features from the [shared protocol](../../README.md#shared-experiment-protocol).
2. Use a single-channel numeric matrix with coefficients on one axis and time frames on the other. Run one 2D CNN with CQCC matrices and one with MFCC matrices. The row index identifies a cepstral coefficient in both inputs.
3. Align windowing and recording-level aggregation with the 1D CNN experiment so the architecture comparison is interpretable. Document how padding is handled.
4. Keep the code and run settings here. Record the input shape, kernel sizes, seed, checkpoint selection rule, and command or notebook for both runs.

Deliver `results/cqcc_predictions.csv` and `results/mfcc_predictions.csv` following the [comparison handoff](../../comparison/README.md#prediction-handoff).
