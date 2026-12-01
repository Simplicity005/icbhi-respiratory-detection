"""Build the recording manifest from the official split and diagnosis files."""

import argparse
import csv
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RAW_AUDIO = REPO.parent / "ICBHI_final_database" / "ICBHI_final_database"
LABELS = ("COPD", "Healthy", "URTI")
SEED = 42
MANIFEST = HERE / "recordings.csv"
ALIASES = {"226_1b1_Pl_sc_Meditron": "226_1b1_Pl_sc_LittC2SE"}


def read_pairs(path):
    pairs = {}
    for line in path.read_text().splitlines():
        if line.strip():
            key, value = line.split()
            if key in pairs:
                raise ValueError(f"Duplicate metadata entry: {key}")
            pairs[key] = value
    return pairs


def build_manifest(audio_dir):
    metadata = REPO / "data" / "metadata"
    diagnoses = read_pairs(metadata / "ICBHI_Challenge_diagnosis.txt")
    splits = read_pairs(metadata / "ICBHI_challenge_train_test.txt")
    rows = []
    for name, partition in sorted(splits.items()):
        patient = name.split("_")[0]
        diagnosis = diagnoses[patient]
        if diagnosis not in LABELS:
            continue
        if partition not in {"train", "test"}:
            raise ValueError(f"Unknown split for {name}: {partition}")
        stem = name
        if not (audio_dir / f"{stem}.wav").is_file():
            stem = ALIASES.get(name, name)
        if not (audio_dir / f"{stem}.wav").is_file():
            raise FileNotFoundError(audio_dir / f"{stem}.wav")
        rows.append(dict(recording_name=name, audio_file=f"{stem}.wav", patient_id=patient,
                         diagnosis=diagnosis, official_split=partition, partition=partition))

    rng = random.Random(SEED)
    validation = set()
    for label in LABELS:
        patients = sorted({r["patient_id"] for r in rows
                           if r["diagnosis"] == label and r["official_split"] == "train"})
        validation.update(rng.sample(patients, max(1, round(len(patients) * 0.2))))
    for row in rows:
        if row["official_split"] == "train" and row["patient_id"] in validation:
            row["partition"] = "validation"
    return rows


def read_manifest():
    with MANIFEST.open(newline="") as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=RAW_AUDIO)
    rows = build_manifest(parser.parse_args().audio_dir)
    with MANIFEST.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for partition in ("train", "validation", "test"):
        subset = [r for r in rows if r["partition"] == partition]
        print(partition, len(subset), "recordings,", len({r["patient_id"] for r in subset}), "patients")
