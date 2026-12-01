# Person 1 · Random Forest

Determine how well a Random Forest can predict the patient diagnosis from a recording summarized into a single feature vector.

## Experiment milestones

**Earlier work.** A Random Forest achieved 0.7664 test macro-F1 in the project's earlier seven-class experiment combining three datasets. The cohort, target labels, and split differ from the current ICBHI experiment. Its score belongs to that earlier study. [Earlier benchmark](../../reports/disease_benchmark_results.csv)

**Current experiment.** The three-class CQCC and MFCC runs are pending. The forest asks how much diagnostic information survives when we average over time. Its predictions will give the two CNN owners a reference for the value of keeping the sequence of sounds.

| Milestone | What to try | What to record for the presentation |
|---|---|---|
| Establish a baseline | Fit a forest on the recording-level coefficient means and standard deviations. Repeat with the other feature type using the same patients and forest settings. | Record validation macro-F1 and recall by diagnosis for each run. Identify one recurring confusion from the predictions. |
| Investigate an error | If validation shows that minority diagnoses are frequently missed, compare the baseline with a class-weighted forest. Keep the features, split, seed, and tree settings fixed. | Show how many Healthy or URTI recordings were recovered and how many COPD recordings acquired a false label. |
| Choose the handoff run | Use validation to select a configuration for each feature type, then score the official recordings. | Give the original and selected settings, the advantage or trade-off that drove the choice, and links to the predictions. |

## Implementation and handoff

1. Start with the recording list, validation patients, and frame-level features agreed in the [shared protocol](../../README.md#shared-experiment-protocol).
2. For each recording, calculate the mean and standard deviation of each CQCC coefficient over valid frames. Repeat independently for MFCC. Each representation gives one fixed-length row per recording.
3. Train and validate one Random Forest per representation using the same tuning procedure. Use only acoustic summaries as predictors. Patient IDs and filenames identify examples and splits.
4. Keep the code and run settings here. Document the pooling rule, forest settings, seed, and command or notebook needed to reproduce both runs.

Deliver `results/cqcc_predictions.csv` and `results/mfcc_predictions.csv` following the [comparison handoff](../../comparison/README.md#prediction-handoff).
