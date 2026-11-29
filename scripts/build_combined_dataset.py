"""
Combined Dataset Builder — Disease Detection Pipeline
======================================================
Merges three datasets into one unified feature CSV for disease classification:

  1. ICBHI 2017    (already processed — features_all.csv)
  2. Lung Sounds Dataset (Kaggle: arashnic/lung-dataset)
         → 112 subjects, 8 disease classes, stethoscope .wav files
  3. Asthma Detection Dataset v2 (Kaggle)
         → 1,211 pre-segmented .wav clips, 5 disease classes

Unified Disease Label Schema (7 classes after merging rare ones):
  0 → Healthy / Normal
  1 → COPD
  2 → Asthma
  3 → Pneumonia
  4 → URTI / Respiratory Infection (URTI + LRTI + Bronchitis + Bronchiolitis)
  5 → Bronchiectasis
  6 → Other (Heart Failure + Pleural Effusion + Lung Fibrosis + Bronchial)

Output:
  data/processed/combined_disease_features.csv
  data/processed/combined_disease_labels.csv
  data/processed/combined_metadata.csv

Usage:
  python scripts/build_combined_dataset.py \
      --lung_sounds_dir  "path/to/lung-dataset" \
      --asthma_dir       "path/to/Asthma_Detection_Dataset_v2" \
      --workers 4
"""

import os
import sys
import glob
import json
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import soundfile as sf
import scipy.signal as signal
import scipy.stats as stats
import librosa

try:
    import soxr
    HAS_SOXR = True
except ImportError:
    HAS_SOXR = False

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from extract_features import extract_cycle_features

PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROCESSED    = os.path.join(PROJECT_ROOT, "data", "processed")
FEATURE_NAMES_JSON = os.path.join(PROCESSED, "feature_names.json")

# ─────────────────────────────────────────────────────────────────────────────
# Unified Disease Label Map
# ─────────────────────────────────────────────────────────────────────────────
DISEASE_LABEL_MAP = {
    # Healthy / Normal
    "healthy":                    0,
    "normal":                     0,
    "n":                          0,

    # COPD
    "copd":                       1,
    "heart failure + copd":       1,

    # Asthma
    "asthma":                     2,
    "asthma and lung fibrosis":   2,

    # Pneumonia
    "pneumonia":                  3,

    # Respiratory Infections (grouped)
    "urti":                       4,
    "lrti":                       4,
    "bronchitis":                 4,
    "bronchiolitis":              4,
    "bron":                       4,

    # Bronchiectasis
    "bronchiectasis":             5,

    # Other / Structural
    "heart failure":              6,
    "pleural effusion":           6,
    "plueral effusion":           6,
    "lung fibrosis":              6,
    "heart failure + lung fibrosis": 6,
    "bronchial":                  6,
}

DISEASE_NAMES = {
    0: "Healthy",
    1: "COPD",
    2: "Asthma",
    3: "Pneumonia",
    4: "Respiratory Infection",
    5: "Bronchiectasis",
    6: "Other",
}

# ─────────────────────────────────────────────────────────────────────────────
# Signal Processing Helpers (same as extract_features.py)
# ─────────────────────────────────────────────────────────────────────────────
TARGET_SR = 16000

def resample(y, orig_sr, target_sr=TARGET_SR):
    if orig_sr == target_sr:
        return y
    if HAS_SOXR:
        return soxr.resample(y, orig_sr, target_sr, quality="HQ")
    return librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)

def bandpass_filter(y, sr=TARGET_SR, lowcut=50.0, highcut=2000.0, order=4):
    nyq = 0.5 * sr
    sos = signal.butter(order, [max(0.001, lowcut/nyq), min(0.999, highcut/nyq)],
                        btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, y)

def normalize(y, peak=0.95):
    y = y - np.mean(y)
    m = np.max(np.abs(y))
    return (y / m * peak).astype(np.float32) if m > 1e-6 else y.astype(np.float32)

def preprocess(wav_path):
    """Load, resample, bandpass-filter, and normalise a .wav file."""
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    y = resample(y, sr)
    y = bandpass_filter(y)
    y = normalize(y)
    return y

def extract_one(args):
    """Worker function: returns (feature_dict, meta_dict) or None on error."""
    wav_path, disease_label, disease_name, source, clip_id = args
    try:
        y = preprocess(wav_path)
        feats = extract_cycle_features(y, sr=TARGET_SR)
        meta = {
            "clip_id":       clip_id,
            "source":        source,
            "wav_path":      wav_path,
            "disease_label": disease_label,
            "disease_name":  disease_name,
            "duration_sec":  len(y) / TARGET_SR,
        }
        return feats, meta
    except Exception as e:
        print(f"  [WARN] Skipped {wav_path}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Loaders
# ─────────────────────────────────────────────────────────────────────────────

def map_label(raw_name: str):
    """Normalise a raw disease string to (int_label, name_string)."""
    key = raw_name.strip().lower()
    label = DISEASE_LABEL_MAP.get(key, None)
    if label is None:
        # partial match only for multi-character keys so 'n' doesn't false-match
        for k, v in DISEASE_LABEL_MAP.items():
            if len(k) > 2 and (k in key or key in k):
                label = v
                break
    if label is None:
        print(f"  [WARN] Unknown disease label: '{raw_name}' → skipped")
        return None, None
    return label, DISEASE_NAMES[label]


def load_icbhi(features_all_csv: str):
    """
    Load already-computed ICBHI features and map diagnosis → disease label.
    Returns (features_df [6898×307], meta_df).
    """
    print("\n[Dataset 1] Loading ICBHI 2017 (pre-computed features)...")
    df = pd.read_csv(features_all_csv)

    # All non-numeric / metadata columns to exclude from feature set
    EXCLUDE_COLS = {
        "cycle_id", "recording_name", "patient_id", "diagnosis",
        "class", "class_id", "is_adventitious", "split", "cycle_duration",
        "equipment", "chest_location", "crackle", "wheeze",
        "cycle_start", "cycle_end", "cycle_idx", "sample_count",
        "age", "sex", "acq_mode", "acq_mode_code",
        "chest_location_code", "rec_idx", "sample_rate", "frames",
        "subtype", "channels", "duration_sec", "normal_cycles",
        "crackle_cycles", "wheeze_cycles", "both_cycles", "num_cycles",
    }

    if os.path.exists(FEATURE_NAMES_JSON):
        with open(FEATURE_NAMES_JSON, "r") as f:
            fn_data = json.load(f)
        if isinstance(fn_data, dict):
            json_cols = [c for v in fn_data.values() if isinstance(v, list) for c in v]
        else:
            json_cols = list(fn_data)
        feature_cols = [c for c in json_cols if c in df.columns]
    else:
        feature_cols = [
            c for c in df.columns
            if c not in EXCLUDE_COLS and pd.api.types.is_numeric_dtype(df[c])
        ]

    rows = []
    feat_rows = []
    for _, row in df.iterrows():
        raw_diag = str(row.get("diagnosis", "")).strip()
        label, name = map_label(raw_diag)
        if label is None:
            continue
        rows.append({
            "clip_id":       f"icbhi_{row.get('cycle_id', _)}",
            "source":        "ICBHI_2017",
            "wav_path":      "",
            "disease_label": label,
            "disease_name":  name,
            "duration_sec":  row.get("cycle_duration", np.nan),
        })
        feat_rows.append(row[feature_cols].values.astype(np.float32))

    meta_df = pd.DataFrame(rows)
    feat_df  = pd.DataFrame(feat_rows, columns=feature_cols)
    print(f"  ICBHI: {len(meta_df)} cycles loaded.")
    print("  Disease distribution:\n    " +
          meta_df["disease_name"].value_counts().to_string().replace("\n", "\n    "))
    return feat_df, meta_df


def collect_lung_sounds(root_dir: str):
    """
    Scan the Kaggle 'lung-dataset' directory.
    Parses filenames like 'BP100_N,N,P R M,70,F.wav' or 'BP108_COPD,E W,P R L ,63,M.wav'
    where the diagnosis sits between the first '_' and first ','.
    Returns list of (wav_path, disease_label, disease_name).
    """
    tasks = []
    wav_files = sorted(glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True))
    for wav in wav_files:
        fname = os.path.basename(wav)
        parent_name = os.path.basename(os.path.dirname(wav))

        # 1. Try filename diagnosis token: <Prefix>_<Diagnosis>,<Sound>,...
        label, name = None, None
        if "_" in fname:
            diag_token = fname.split("_", 1)[1].split(",")[0].strip()
            label, name = map_label(diag_token)

        # 2. Fallback to parent folder name if not matched
        if label is None and parent_name.lower() not in {"audio files", "stethoscope files", "lung-dataset"}:
            label, name = map_label(parent_name)

        if label is not None:
            tasks.append((wav, label, name))
        else:
            print(f"  [WARN] Could not parse label from filename: {fname}")
    return tasks


def collect_asthma_v2(root_dir: str):
    """
    Scan the Asthma Detection Dataset v2 recursively.
    Handles nested wrapper directories by reading each .wav file's immediate
    parent folder name (asthma/, Bronchial/, copd/, healthy/, pneumonia/).
    """
    tasks = []
    wav_files = sorted(glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True))
    for wav in wav_files:
        class_dir = os.path.basename(os.path.dirname(wav))
        label, name = map_label(class_dir)
        if label is not None:
            tasks.append((wav, label, name))
    return tasks


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build Combined Disease Detection Dataset")
    parser.add_argument("--lung_sounds_dir", type=str, default=None,
                        help="Root folder of the Kaggle Lung Sounds Dataset (arashnic/lung-dataset)")
    parser.add_argument("--asthma_dir", type=str, default=None,
                        help="Root folder of Asthma Detection Dataset v2")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of parallel workers for feature extraction")
    parser.add_argument("--icbhi_features", type=str,
                        default=os.path.join(PROCESSED, "features_all.csv"),
                        help="Path to ICBHI features_all.csv (pre-computed)")
    args = parser.parse_args()

    os.makedirs(PROCESSED, exist_ok=True)
    t0 = time.time()

    all_feat_dfs = []
    all_meta_dfs = []

    # ── Dataset 1: ICBHI (pre-computed) ────────────────────────────────────
    if os.path.exists(args.icbhi_features):
        feat_df, meta_df = load_icbhi(args.icbhi_features)
        all_feat_dfs.append(feat_df)
        all_meta_dfs.append(meta_df)
    else:
        print(f"[WARN] ICBHI features not found at {args.icbhi_features} — skipping.")

    # ── Collect new dataset tasks ──────────────────────────────────────────
    new_tasks = []  # list of (wav_path, label, name, source)

    if args.lung_sounds_dir and os.path.isdir(args.lung_sounds_dir):
        print(f"\n[Dataset 2] Scanning Lung Sounds Dataset at: {args.lung_sounds_dir}")
        ls_tasks = collect_lung_sounds(args.lung_sounds_dir)
        print(f"  Found {len(ls_tasks)} .wav files.")
        for t in ls_tasks:
            new_tasks.append((*t, "LungSounds_Kaggle"))
    else:
        print("\n[Dataset 2] --lung_sounds_dir not provided or not found — skipping.")

    if args.asthma_dir and os.path.isdir(args.asthma_dir):
        print(f"\n[Dataset 3] Scanning Asthma Detection v2 at: {args.asthma_dir}")
        as_tasks = collect_asthma_v2(args.asthma_dir)
        print(f"  Found {len(as_tasks)} .wav files.")
        for t in as_tasks:
            new_tasks.append((*t, "AsthmaDetection_v2"))
    else:
        print("\n[Dataset 3] --asthma_dir not provided or not found — skipping.")

    # ── Extract features for new datasets ──────────────────────────────────
    if new_tasks:
        print(f"\n[Feature Extraction] Extracting features for {len(new_tasks)} new audio clips...")
        worker_args = [
            (wav, lbl, name, src, f"{src}_{i}")
            for i, (wav, lbl, name, src) in enumerate(new_tasks)
        ]

        feat_rows, meta_rows = [], []
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(extract_one, a): a for a in worker_args}
            done = 0
            for fut in as_completed(futures):
                result = fut.result()
                done += 1
                if done % 100 == 0 or done == len(worker_args):
                    print(f"  Progress: {done}/{len(worker_args)} clips processed", flush=True)
                if result is None:
                    continue
                feats, meta = result
                feat_rows.append(feats)
                meta_rows.append(meta)

        if feat_rows:
            new_feat_df = pd.DataFrame(feat_rows)
            new_meta_df = pd.DataFrame(meta_rows)
            all_feat_dfs.append(new_feat_df)
            all_meta_dfs.append(new_meta_df)
            print(f"\n  Extracted features for {len(feat_rows)} clips successfully.")

    # ── Combine & align columns ────────────────────────────────────────────
    print("\n[Merging] Combining all datasets...")
    if not all_feat_dfs:
        print("ERROR: No data was loaded. Check your paths.")
        return

    # Align feature columns — fill missing with 0
    all_cols = set()
    for df in all_feat_dfs:
        all_cols.update(df.columns)
    all_cols = sorted(list(all_cols))

    aligned = []
    for df in all_feat_dfs:
        missing = [c for c in all_cols if c not in df.columns]
        for c in missing:
            df[c] = 0.0
        aligned.append(df[all_cols])

    combined_feat = pd.concat(aligned, ignore_index=True)
    combined_meta = pd.concat(all_meta_dfs, ignore_index=True)

    # ── Save outputs ───────────────────────────────────────────────────────
    feat_out = os.path.join(PROCESSED, "combined_disease_features.csv")
    meta_out = os.path.join(PROCESSED, "combined_disease_metadata.csv")
    label_out = os.path.join(PROCESSED, "combined_disease_labels.csv")

    combined_feat.to_csv(feat_out, index=False)
    combined_meta.to_csv(meta_out, index=False)
    combined_meta[["clip_id", "disease_label", "disease_name", "source"]].to_csv(label_out, index=False)

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "="*65)
    print("       COMBINED DATASET BUILD COMPLETE")
    print("="*65)
    print(f"Total clips:    {len(combined_meta)}")
    print(f"Total features: {combined_feat.shape[1]}")
    print(f"Time elapsed:   {elapsed:.1f}s\n")
    print("Disease distribution (combined):")
    dist = combined_meta.groupby(["disease_label", "disease_name"]).size().reset_index(name="count")
    dist["pct"] = (dist["count"] / len(combined_meta) * 100).round(1)
    print(dist.to_string(index=False))
    print(f"\nSource breakdown:")
    print(combined_meta["source"].value_counts().to_string())
    print(f"\nOutputs saved to: {PROCESSED}")
    print(f"  {feat_out}")
    print(f"  {meta_out}")
    print(f"  {label_out}")
    print("="*65)
    print("\nNEXT STEP: Run train_disease_model.py to train the classifier.")


if __name__ == "__main__":
    main()
