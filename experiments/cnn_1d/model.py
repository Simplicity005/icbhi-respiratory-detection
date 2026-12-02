"""A compact 1D temporal CNN with one duration-pooled prediction per recording."""

import numpy as np
import torch
from torch import nn

WINDOW = 128


def feature_stats(matrices):
    """Estimate per-coefficient mean and std using only training frames."""
    count = sum(x.shape[1] for x in matrices)
    mean = sum(x.sum(axis=1, dtype=np.float64) for x in matrices) / count
    var = sum(((x - mean[:, None]) ** 2).sum(axis=1) for x in matrices) / count
    return (
        torch.from_numpy(mean.astype("float32")),
        torch.from_numpy(np.sqrt(var).clip(1e-5).astype("float32")),
    )


def windows(matrix, mean, std, shuffle_rng=None):
    """Split a (C, T) matrix into (N, C, 128) windows and duration weights."""
    frames = torch.from_numpy(matrix)
    frames = (frames - mean[:, None]) / std[:, None]
    length = frames.shape[1]
    patches, weights = [], []
    for start in range(0, length, WINDOW):
        end = min(start + WINDOW, length)
        patch = frames[:, max(0, end - WINDOW):end]
        if patch.shape[1] < WINDOW:
            patch = torch.cat((patch, patch[:, -1:].expand(-1, WINDOW - patch.shape[1])), dim=1)
        if shuffle_rng is not None:
            perm = torch.from_numpy(shuffle_rng.permutation(WINDOW))
            patch = patch[:, perm]
        patches.append(patch)
        weights.append((end - start) / length)
    return torch.stack(patches), torch.tensor(weights, dtype=torch.float32)


def collate(recordings):
    patches, weights, labels = zip(*recordings)
    owner = torch.repeat_interleave(
        torch.arange(len(labels)),
        torch.tensor([len(p) for p in patches]),
    )
    return torch.cat(patches), torch.cat(weights), owner, torch.tensor(labels)


class RecordingCNN1D(nn.Module):
    """Temporal 1D CNN treating cepstral coefficients as channels over time."""

    def __init__(self, in_channels, classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(128, classes),
        )

    def pooled_embedding(self, patches, weights, owner, recording_count):
        embeddings = self.encoder(patches)
        pooled = embeddings.new_zeros((recording_count, embeddings.shape[1]))
        pooled.index_add_(0, owner, embeddings * weights[:, None])
        return pooled

    def forward(self, patches, weights, owner, recording_count):
        return self.classifier(self.pooled_embedding(patches, weights, owner, recording_count))
