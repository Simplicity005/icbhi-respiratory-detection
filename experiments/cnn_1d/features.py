"""Extract aligned CQCC and MFCC matrices for the 1D CNN using the shared recording manifest."""

import argparse
import csv
import os
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import soxr
from scipy.fft import dct
from scipy.interpolate import interp1d

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SHARED_MANIFEST = REPO / "experiments" / "cnn_2d" / "recordings.csv"
CACHE = HERE / "cache"
LABELS = ("COPD", "Healthy", "URTI")
SEED = 42

RATE = 4000
HOP = 128
FMIN = 62.5
BINS_PER_OCTAVE = 24
CQT_BINS = 120
COEFFICIENTS = 20


def default_audio_dir():
    """Locate the ICBHI WAV directory (repo root or parent workspace)."""
    candidates = [
        REPO / "ICBHI_final_database",
        REPO.parent / "ICBHI_final_database",
        REPO.parent / "ICBHI_final_database" / "ICBHI_final_database",
    ]
    for path in candidates:
        if path.is_dir() and len(list(path.glob("*.wav"))) >= 900:
            return path
    return candidates[0]


def read_manifest():
    with SHARED_MANIFEST.open(newline="") as stream:
        return list(csv.DictReader(stream))


def extract(path):
    """Extract aligned 20xT CQCC and MFCC float32 matrices from one WAV file."""
    audio, original_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if original_rate != RATE:
        mono = soxr.resample(mono, original_rate, RATE, quality="HQ")
    mono -= mono.mean()
    mono /= max(float(np.max(np.abs(mono))), 1e-8)

    frequencies = librosa.cqt_frequencies(CQT_BINS, fmin=FMIN, bins_per_octave=BINS_PER_OCTAVE)
    cqt = librosa.cqt(
        mono, sr=RATE, hop_length=HOP, fmin=FMIN, n_bins=CQT_BINS,
        bins_per_octave=BINS_PER_OCTAVE, pad_mode="constant",
    )
    log_power = np.log(np.maximum(np.abs(cqt) ** 2, 1e-10))
    linear_grid = np.linspace(frequencies[0], frequencies[-1], 257)
    uniform_log_power = interp1d(frequencies, log_power, axis=0, assume_sorted=True)(linear_grid)
    cqcc = dct(uniform_log_power, type=2, axis=0, norm="ortho")[:COEFFICIENTS]

    mel = librosa.feature.melspectrogram(
        y=mono, sr=RATE, n_fft=256, hop_length=HOP,
        n_mels=40, fmin=FMIN, fmax=frequencies[-1],
    )
    mfcc = dct(np.log(np.maximum(mel, 1e-10)), type=2, axis=0, norm="ortho")[:COEFFICIENTS]
    if cqcc.shape != mfcc.shape or not (np.isfinite(cqcc).all() and np.isfinite(mfcc).all()):
        raise ValueError(f"Invalid feature matrices for {path}")
    return {"cqcc": cqcc.astype("float32"), "mfcc": mfcc.astype("float32")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=default_audio_dir())
    audio_dir = parser.parse_args().audio_dir
    rows = read_manifest()
    CACHE.mkdir(exist_ok=True)
    extracted = 0
    for index, row in enumerate(rows, start=1):
        target = CACHE / (row["recording_name"] + ".npz")
        if target.is_file():
            continue
        matrices = extract(audio_dir / row["audio_file"])
        with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".npz", delete=False) as tmp:
            tmp_path = tmp.name
        np.savez(tmp_path, **matrices)
        os.replace(tmp_path, target)
        extracted += 1
        if index % 100 == 0 or index == len(rows):
            print(f"Extracted {index}/{len(rows)} recordings", flush=True)
    print(f"Cache ready ({len(rows)} recordings, {extracted} newly extracted).")


if __name__ == "__main__":
    main()
