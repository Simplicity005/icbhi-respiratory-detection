"""Training-only crackle and wheeze supervision from annotated respiratory cycles."""

import math
import random
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from cohort import RAW_AUDIO
from features import HOP, RATE
from model import collate, windows


def annotated_breaths(row, matrix, mean, std):
    path = RAW_AUDIO / Path(row["audio_file"]).with_suffix(".txt")
    breaths = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        start, end, crackle, wheeze = line.split()
        # Features are centered: a frame belongs when start <= frame center < end.
        first = max(0, math.ceil(float(start) * RATE / HOP))
        last = min(matrix.shape[1], math.ceil(float(end) * RATE / HOP))
        if last > first:
            flags = (int(crackle), int(wheeze))
            if any(flag not in (0, 1) for flag in flags):
                raise ValueError(f"Invalid sound annotation in {path}: {line}")
            breaths.append((*windows(matrix[:, first:last], mean, std), flags))
    if not breaths:
        raise ValueError(f"No annotated breath overlaps the feature frames: {path}")
    return breaths


class BreathCollator:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def __call__(self, batch):
        recordings, breath_lists = zip(*batch)
        sampled = [self.rng.choice(breaths) for breaths in breath_lists]
        return (*collate(recordings), collate(sampled))


def breath_loss(net, batch):
    patches, weights, owners, targets = batch
    embeddings = net.pooled_embedding(patches, weights, owners, len(targets))
    logits = net.sound_head(embeddings)
    return 0.25 * binary_cross_entropy_with_logits(logits, targets.to(torch.float32))
