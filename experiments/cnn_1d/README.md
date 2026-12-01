# Person 2 · 1D CNN

Test whether a CNN can use the timing of acoustic patterns within a lung recording to predict the patient diagnosis.

1. Use the recording list, validation patients, and frame-level features from the [shared protocol](../../README.md#shared-experiment-protocol).
2. Treat the coefficients as input channels and slide the convolution along time. Run the model once with CQCC sequences and once with MFCC sequences.
3. Document how you handle variable recording lengths. If you use windows, keep each recording's windows together and combine their outputs into one recording prediction. Use the same procedure for both representations.
4. Keep the code and run settings here. Record the network architecture, input shape, seed, checkpoint selection rule, and command or notebook for both runs.

Deliver `results/cqcc_predictions.csv` and `results/mfcc_predictions.csv` following the [comparison handoff](../../comparison/README.md#prediction-handoff).
