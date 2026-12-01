"""A compact 2D CNN with one pooled prediction per recording."""

import numpy as np
import torch
from torch import nn

WINDOW = 128


def feature_stats(matrices):
    """Estimate per-coefficient moments using only valid training frames."""
    count = sum(x.shape[1] for x in matrices)
    mean = sum(x.sum(axis=1, dtype=np.float64) for x in matrices) / count
    var = sum(((x - mean[:, None]) ** 2).sum(axis=1) for x in matrices) / count
    return torch.from_numpy(mean.astype("float32")), torch.from_numpy(np.sqrt(var).clip(1e-5).astype("float32"))


def windows(matrix, mean, std):
    frames = torch.from_numpy(matrix)
    frames = (frames - mean[:, None]) / std[:, None]
    length = frames.shape[1]
    patches, weights = [], []
    for start in range(0, length, WINDOW):
        end = min(start + WINDOW, length)
        patch = frames[:, max(0, end - WINDOW):end]
        if patch.shape[1] < WINDOW:
            patch = torch.cat((patch, patch[:, -1:].expand(-1, WINDOW - patch.shape[1])), dim=1)
        patches.append(patch)
        weights.append((end - start) / length)
    return torch.stack(patches).unsqueeze(1), torch.tensor(weights)


def collate(recordings):
    patches, weights, labels = zip(*recordings)
    owner = torch.repeat_interleave(torch.arange(len(labels)), torch.tensor([len(p) for p in patches]))
    return torch.cat(patches), torch.cat(weights), owner, torch.tensor(labels)


class RecordingCNN(nn.Module):
    def __init__(self, classes, *, attention=False, breath_supervision=False):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 12, 3, padding=1), nn.GroupNorm(3, 12), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(12, 24, 3, padding=1), nn.GroupNorm(6, 24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, classes))
        self.attention = None
        if attention:
            # Keep initialization and dropout RNG for the shared layers paired with the control.
            with torch.random.fork_rng(devices=[]):
                self.attention = nn.Sequential(nn.Linear(128, 16), nn.Tanh(), nn.Linear(16, 1))
                nn.init.zeros_(self.attention[-1].weight)
                nn.init.zeros_(self.attention[-1].bias)
        self.sound_head = None
        if breath_supervision:
            with torch.random.fork_rng(devices=[]):
                self.sound_head = nn.Linear(128, 2)

    def pooled_embedding(self, patches, weights, owner, recording_count):
        embeddings = self.encoder(patches)
        if self.attention is not None:
            scores = self.attention(embeddings).flatten() + weights.log()
            # Normalize independently within each recording, preserving the duration prior.
            maxima = scores.new_full((recording_count,), -torch.inf)
            maxima.scatter_reduce_(0, owner, scores.detach(), reduce="amax")
            mass = (scores - maxima[owner]).exp()
            totals = mass.new_zeros(recording_count).index_add_(0, owner, mass)
            weights = mass / totals[owner]
        pooled = embeddings.new_zeros((recording_count, embeddings.shape[1]))
        pooled.index_add_(0, owner, embeddings * weights[:, None])
        return pooled

    def forward(self, patches, weights, owner, recording_count):
        return self.classifier(self.pooled_embedding(patches, weights, owner, recording_count))
