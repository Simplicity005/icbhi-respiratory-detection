# 🎤 Speaker Script — ICBHI Respiratory Sound Detection

---

## Slide 1 — Title Slide
*[Opening — set the scene]*

"Good [morning/afternoon], everyone. Today I'm presenting our machine learning project on automated respiratory sound detection — specifically, training a system to listen to digital stethoscope recordings and classify the sounds it hears into four clinically meaningful categories: Normal breathing, Crackles, Wheezes, or Both.

We're working with the ICBHI 2017 Challenge database — the largest publicly available, clinician-annotated lung sound dataset in the world — covering 126 patients, 920 audio recordings, and 6,898 individually labelled breath cycles. So far, we've completed the first four phases of a five-phase pipeline."

---

## Slide 2 — Project Overview & Motivation
*[Why does this matter?]*

"Let's start with the why. When a doctor listens to your lungs through a stethoscope, they're doing something incredibly complex — detecting subtle acoustic patterns that took years to learn. The problem is this assessment is completely subjective. It depends on the physician's experience, the room's noise level, and even how tired they are that day.

Respiratory diseases — COPD, Pneumonia, Asthma, Bronchiectasis — collectively affect over 500 million people globally. Early, accurate detection makes a dramatic difference in outcomes.

Our goal is to build an end-to-end machine learning pipeline that automates this process: raw audio goes in, a disease classification comes out. We follow the official ICBHI challenge evaluation protocol, which ensures our results are directly comparable to published research."

---

## Slide 3 — The Dataset
*[Understanding what we're working with]*

"Before writing a single line of model code, we needed to deeply understand the data. The ICBHI 2017 database is labelled at the breath cycle level — each cycle gets one of four labels.

Normal cycles — 52.8% — sound like smooth, gentle airflow. Clean.
Crackle cycles — 27% — sound like someone peeling Velcro or popping bubble wrap. These are explosive pops caused by collapsed small airways suddenly opening. They're a hallmark of Pneumonia and Bronchiectasis.
Wheeze cycles — 12.8% — a high-pitched continuous musical whistle lasting more than 100 milliseconds. Narrowed airways vibrating. Classic in COPD and Asthma.
Both — 7.3% — the most severe, where crackles and wheezes occur within the same breath.

Notice the severe imbalance here: Normal is 7 times more common than Both. This is one of the hardest challenges we faced."

---

## Slide 4 — Phase 1: EDA
*[What we discovered]*

"In Phase 1 — our Exploratory Data Analysis — we parsed all 920 recordings, all annotation files, and merged them with patient demographic and diagnosis metadata.

Here's what we found: patients range from infants to 85-year-olds, with both adult and pediatric cohorts. Recordings come from four different digital stethoscopes, recorded at four completely different native sampling rates — ranging from 4 kilohertz all the way up to 44.1 kilohertz. Seven different chest auscultation positions were used.

The key structural finding was this: the official train-test split has zero patient overlap. Not a single patient appears in both sets. This is called a patient-independent split, and it's critical — it prevents data leakage and ensures the model generalises to truly unseen patients.

On the right, Figure 6 shows Mel-spectrograms of all four sound classes. Even visually, you can see the crackle's sharp vertical bursts and the wheeze's horizontal harmonic bands — these are exactly the patterns our feature engineering later tries to capture numerically."

---

## Slide 5 — EDA Deep Dive
*[The technical details]*

"Going deeper on the EDA findings:

Top left — Figure 3 shows the sampling rate problem. Different stethoscope manufacturers use completely different sampling rates. The ICBHI challenge was recorded on devices producing 4kHz, 10kHz, 22.05kHz, and 44.1kHz audio. Before we can do anything, we need to standardise this.

Top right — Figure 2 shows the equipment and chest location breakdown. The AKG and LittC2SE microphones dominate the dataset. The Posterior Right position — the canonical auscultation site — has the most recordings.

Bottom — Figure 5 is one of the most important findings: the train/test class proportions are remarkably consistent. Normal is 53% in both sets, Crackle is about 27% in both. This means the test set is a genuine benchmark — not cherry-picked."

---

## Slide 6 — Phase 2: Preprocessing & Segmentation
*[Cleaning the signal]*

"Phase 2 was the audio signal processing phase.

Step 1: Resampling. We resample every recording to a uniform 16 kilohertz using the soxr C library at High Quality mode. This eliminates the device-dependent variation.

Step 2: Bandpass filtering. We apply a 4th-order Butterworth bandpass filter between 50 Hz and 2,000 Hz, using zero-phase Second-Order Sections — this means no phase distortion. The low cutoff removes heart sound interference below 50 Hz. The high cutoff removes transducer noise above 2,000 Hz. Respiratory sounds of clinical interest all fall within this band.

Step 3: DC removal and normalisation. We demean the signal to remove any DC offset introduced by the microphone, then peak-normalise to 0.95 to prevent clipping.

Step 4: Segmentation. Each recording comes with a companion text file listing expert-annotated start and end timestamps for every breath cycle. We use these boundaries to slice out 6,898 individual cycles from the 920 recordings.

The output — clean, standardised, segmented audio ready for feature extraction."

---

## Slide 7 — Phase 3: Feature Engineering
*[Translating audio to numbers]*

"This is where we turn audio into something a machine learning model can actually learn from.

We extract 307 handcrafted acoustic features per breath cycle, organised into four families:

MFCCs — Mel-Frequency Cepstral Coefficients — capture the 'texture' or timbre of the sound. Think of them as a fingerprint of the sound's frequency profile. We compute 20 coefficients, their first and second temporal derivatives (delta and delta-delta), and summarise each using mean, standard deviation, skewness, and kurtosis. That gives us 240 features.

Spectral Descriptors — 38 features — measure whether the sound is bright or dull. Spectral centroid (where the energy is concentrated), bandwidth, rolloff frequency, flatness, and contrast across seven octave sub-bands.

Temporal Dynamics — 9 features — capture the time-domain behaviour. Zero-crossing rate detects rapid oscillations like crackles; RMS energy tracks loudness dynamics.

Chroma STFT — 24 features — detects musical harmonic structure across 12 pitch classes. Wheezes are essentially musical whistles — this family is specifically sensitive to them.

The total: 307 features per cycle. We export these as train/test CSV files following the official ICBHI patient-independent split."

---

## Slide 8 — Feature Space Visualisation
*[Can we see the classes?]*

"After extracting features, we projected the 307-dimensional space down to 2D using PCA and t-SNE.

The PCA plot on the left shows some structure — Normal cycles (green) tend to cluster apart from the abnormal classes — but there's significant overlap, especially between Wheeze and Both.

The t-SNE plot on the right is more revealing. t-SNE is a non-linear dimensionality reduction that preserves local neighbourhood structure. We can see tighter within-class clusters forming, and the Normal class is more distinctly separated.

But the overlap between Wheeze and Both — and sometimes Crackle — is clearly visible here. This pre-visualisation tells us that even with 307 good features, classical linear models will struggle with the minority classes. It's one of the main motivations for Phase 5's deep learning approach."

---

## Slide 9 — Phase 4: Model Training
*[The classifiers we built]*

"In Phase 4, we trained four classical machine learning classifiers and benchmarked them on two tasks.

For the four-class task, we classify each cycle into Normal, Crackle, Wheeze, or Both. For the binary task, it's simply Normal versus any Adventitious sound.

The four models were: Random Forest with 300 trees and balanced class weights; LightGBM — a fast gradient-boosted decision tree framework with imbalance correction; Support Vector Machine with an RBF kernel and StandardScaler; and Logistic Regression as our linear baseline.

Our validation protocol is crucial. We use 5-Fold GroupKFold cross-validation on the training set, where groups are defined by patient_id. This guarantees zero patient leakage between folds — every patient's cycles stay in either the training or validation fold, never both.

We evaluate using the official ICBHI metrics: Specificity — how well we detect Normal breathing; Sensitivity — average recall on all disease classes; and the ICBHI Score — their arithmetic mean."

---

## Slide 10 — Benchmark Results
*[The numbers]*

"Let's look at results.

For the 4-class task, LightGBM comes out on top with an ICBHI score of 42.85% — driven by its strong specificity of 56%, meaning it correctly identifies 56% of Normal cycles. Sensitivity across disease classes is 29.7%, which reflects the challenge of the minority classes.

For the binary task, results are significantly stronger — all four models cluster between 54.7% and 55.7% ICBHI score. LightGBM edges ahead at 55.7%.

An important observation: Logistic Regression achieves the highest sensitivity in the binary task at 64.8%, but at the cost of very low specificity — 44.5%. It's overcalling abnormal. The ICBHI score balances both, which is why it's the primary benchmark metric.

These scores sit in the range of what published papers report for classical feature-based approaches on this dataset. Phase 5 deep learning methods in the literature reach 60-65%."

---

## Slide 11 — Result Visualisations
*[Reading the figures]*

"Three figures summarise our results:

Figure 11 on the left is a grouped bar chart comparing all four models across both tasks. You can see the binary task consistently scores higher for all models, confirming the 4-class problem is significantly harder.

Figure 12 in the centre shows normalised confusion matrices for the 4-class task. Notice the dark diagonal elements for Normal and Crackle — those classes have the most data and are learned best. The Wheeze and Both rows are lighter — the model struggles with these minority classes, predicting them less accurately.

Figure 13 on the right shows the top 20 acoustic biomarkers by LightGBM feature importance. MFCC delta features and spectral centroid statistics dominate — confirming that texture dynamics and brightness capture the most discriminative information for respiratory disease classification."

---

## Slide 12 — Challenges & What's Next
*[Honest reflection and the road ahead]*

"To be transparent about the challenges:

The class imbalance is severe. The Both class has only 7.3% of cycles. Even with class-weight balancing, classical models under-predict minority classes.

Handcrafted features have a ceiling. We extract 307 carefully designed features, but they're still an approximation. Temporal dependencies between frames — the fact that a crackle has a specific onset-sustain-decay signature — are partially captured by delta features but not fully.

The multi-device heterogeneity adds noise that standardisation alone can't fully remove.

And these results, while competitive for classical methods, are well below human expert performance.

Phase 5 is designed to address all of this. We'll treat each breath cycle as a Mel-spectrogram image — a 2D visual representation of sound — and feed it into convolutional neural networks pre-trained on audio tasks. We're targeting EfficientNet and the Audio Spectrogram Transformer. With data augmentation and multi-task learning, we aim to push above 60% ICBHI score."

---

## Slide 13 — Thank You
*[Closing]*

"To summarise what we've built across four phases:

We explored and understood a complex, heterogeneous medical audio dataset with 126 patients and nearly 7,000 labelled breath cycles.

We built a production-quality preprocessing pipeline to standardise, filter, and segment raw recordings.

We engineered 307 acoustic biomarkers capturing timbre, pitch, loudness, and harmonic structure.

We benchmarked four ML classifiers with rigorous patient-aware evaluation, achieving 42.85% on the 4-class ICBHI challenge and 55.7% on the binary task.

The next step — Phase 5 — takes us into deep learning, where we expect significant gains.

Thank you — happy to take any questions!"

---
*Script generated automatically from project pipeline code and README.*
