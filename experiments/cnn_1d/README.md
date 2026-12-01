# Person 2 · 1D CNN

Test whether a CNN can use the timing of acoustic patterns within a lung recording to predict the patient diagnosis.

## Experiment milestones

**Starting question.** Two recordings can have similar average coefficients even if one contains a short, distinctive sound. The forest reduces each recording to summary statistics. The 1D CNN keeps the order of the frames and learns filters along time. Both 1D CNN runs are pending.

| Milestone | What to try | What to record for the presentation |
|---|---|---|
| Establish a temporal baseline | Train the same small temporal CNN on CQCC, then on MFCC. Use the shared patients, window lengths, and recording-level pooling in both runs. | Record the selected epochs, validation macro-F1, and recall by diagnosis. Identify where the two representations make different errors. |
| Test the role of timing | As a follow-up, train a control with the frames shuffled within each window. Apply the same seeded shuffle procedure during validation, keeping every coefficient vector intact. | Compare ordered and shuffled validation predictions. A drop would support the value of within-window timing. A similar score would leave that question open. |
| Compare with the other models | Export the selected runs for the official and unseen-patient views. Compare the same feature type across the forest, 1D CNN, and 2D CNN. | Name the diagnoses that gained or lost recall. Record any differences in sampling or pooling that could also explain the result. |

The [shared recording list](../cnn_2d/recordings.csv) and [2D CNN windowing and pooling settings](../cnn_2d/README.md#features-and-model) are available for the baseline.

## Implementation and handoff

1. Use the recording list, validation patients, and frame-level features from the [shared protocol](../../README.md#shared-experiment-protocol).
2. Treat the coefficients as input channels and slide the convolution along time. Run the model once with CQCC sequences and once with MFCC sequences.
3. Document how you handle variable recording lengths. If you use windows, keep each recording's windows together and combine their outputs into one recording prediction. Use the same procedure for both representations.
4. Keep the code and run settings here. Record the network architecture, input shape, seed, checkpoint selection rule, and command or notebook for both runs.

Deliver `results/cqcc_predictions.csv` and `results/mfcc_predictions.csv` following the [comparison handoff](../../comparison/README.md#prediction-handoff).
