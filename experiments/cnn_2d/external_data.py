"""Prepare the versioned KAUH training and BRACETS external-test cohorts."""

import argparse
import csv
import hashlib
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cohort import RAW_AUDIO, REPO, read_manifest
from features import CACHE, extract, normalized_audio

EXTERNAL = REPO / "data" / "external"
MANIFEST = REPO / "data" / "metadata" / "icbhi_kauh_bracets.csv"
CACHE_EXTERNAL = CACHE / "external"


def kauh_labels(workbook):
    # In the v3 annotation workbook, row 2 is P1 and row 113 is P112.
    with zipfile.ZipFile(workbook) as book:
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        strings = ["".join(t.text or "" for t in item.findall(".//s:t", ns))
                   for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        labels = {}
        for row in ET.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(".//s:row", ns):
            index = int(row.get("r"))
            if 2 <= index <= 113:
                cell = row.find(f"s:c[@r='E{index}']/s:v", ns)
                labels[index - 1] = strings[int(cell.text)].strip().casefold()
    return labels


def save_external(archive, member, source, patient, label, site):
    name = f"{source}_{Path(member).stem}" if source == "BRACETS" else f"KAUH_P{patient}_EXT"
    path = EXTERNAL / source / (name + ".wav")
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = archive.read(member)  # ZipFile checks the original member CRC.
    temp = path.with_suffix(".tmp")
    temp.write_bytes(audio)
    temp.replace(path)
    return dict(recording_name=name, patient_id=f"{source}:{patient}", diagnosis=label, source=source,
                partition="train" if source == "KAUH" else "external_test", site=site,
                filter_mode="extended", archive_member=member, audio_path=path.relative_to(REPO).as_posix())


def collect_external(kauh, workbook, bracets):
    labels = kauh_labels(workbook)
    rows = []
    with zipfile.ZipFile(kauh) as archive:
        for member in sorted(archive.namelist()):
            match = re.fullmatch(r"EP(\d+)_([^,]+),.*\.wav", Path(member).name, re.I)
            if not match:
                continue
            patient = int(match[1])
            label = labels[patient]
            if label not in {"n", "copd"}:
                continue
            if match[2].strip().casefold() != label:
                raise ValueError(f"KAUH diagnosis mismatch: {member}")
            rows.append(save_external(archive, member, "KAUH", patient, "Healthy" if label == "n" else "COPD",
                                      "King Abdullah University Hospital"))
    with zipfile.ZipFile(bracets) as archive:
        with archive.open("Metadata/Metadata.txt") as stream:
            subjects = {r["SubjectID"]: r for r in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))}
        for member in sorted(archive.namelist()):
            match = re.fullmatch(r"Data/(\d+)/Sound/EXTD/[^/]+\.wav", member)
            if match:
                patient = match[1]
                info = subjects[patient]
                if info["Diagnosis"] in {"Healthy", "COPD"}:
                    rows.append(save_external(archive, member, "BRACETS", patient, info["Diagnosis"], info["Place"]))
    supports = Counter((r["source"], r["diagnosis"]) for r in rows)
    if supports != {("KAUH", "Healthy"): 35, ("KAUH", "COPD"): 9,
                    ("BRACETS", "Healthy"): 176, ("BRACETS", "COPD"): 384}:
        raise ValueError(f"Unexpected source counts: {supports}")
    subjects = Counter((source, label) for source, label, _ in
                       {(r["source"], r["diagnosis"], r["patient_id"]) for r in rows})
    if subjects != {("KAUH", "Healthy"): 35, ("KAUH", "COPD"): 9,
                    ("BRACETS", "Healthy"): 8, ("BRACETS", "COPD"): 32}:
        raise ValueError(f"Unexpected patient counts: {subjects}")
    return rows


def fingerprints(path):
    with path.open("rb") as f:
        file_hash = hashlib.file_digest(f, "sha256").hexdigest()
    mono = normalized_audio(path)
    pcm = np.rint(mono * 32767).astype("<i2")
    return file_hash, hashlib.sha256(pcm.tobytes()).hexdigest()


def prepare(args):
    rows = []
    for r in read_manifest():
        path = RAW_AUDIO / r["audio_file"]
        rows.append(dict(recording_name=r["recording_name"], patient_id="ICBHI:" + r["patient_id"],
                         diagnosis=r["diagnosis"], source="ICBHI", partition=r["partition"], site="",
                         filter_mode="", archive_member="", audio_path=path.relative_to(REPO).as_posix()))
    rows.extend(collect_external(args.kauh, args.workbook, args.bracets))
    if len(rows) != len({r["recording_name"] for r in rows}):
        raise ValueError("Duplicate recording IDs")
    hashes = defaultdict(set)
    CACHE_EXTERNAL.mkdir(parents=True, exist_ok=True)
    for r in rows:
        path = REPO / r["audio_path"]
        r["file_sha256"], r["normalized_pcm_sha256"] = fingerprints(path)
        for key in (r["file_sha256"], r["normalized_pcm_sha256"]):
            hashes[key].add((r["source"], r["patient_id"], r["partition"]))
        if r["source"] != "ICBHI":
            matrices = extract(path)
            dest = CACHE_EXTERNAL / (r["recording_name"] + ".npz")
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, **matrices)
            tmp.replace(dest)
    conflicting = [groups for groups in hashes.values() if len(groups) > 1]
    if conflicting:
        raise ValueError(f"Audio duplicated across sources, patients or partitions: {conflicting[:5]}")
    temp = MANIFEST.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(MANIFEST)
    print(f"Prepared {len(rows)} recording entries, {len(hashes)} distinct fingerprints.", flush=True)


def combined_rows():
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kauh", type=Path, default=EXTERNAL / "KAUH.zip")
    parser.add_argument("--workbook", type=Path, default=EXTERNAL / "KAUH.xlsx")
    parser.add_argument("--bracets", type=Path, default=EXTERNAL / "BRACETS.zip")
    prepare(parser.parse_args())
