"""A compact 2D CNN with one pooled prediction per recording."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WINDOW = 128


def apply_cmn(matrix, drop_c0=False):
    """Per-recording Cepstral Mean Normalization to remove static stethoscope coloration."""
    out = matrix - matrix.mean(axis=1, keepdims=True)
    if drop_c0:
        out = out[1:]
    return out.astype("float32", copy=False)


def feature_stats(matrices, *, cmn=False, drop_c0=False):
    """Estimate per-coefficient moments using only valid training frames."""
    if cmn or drop_c0:
        matrices = [apply_cmn(x, drop_c0=drop_c0) if cmn else x[1:] for x in matrices]
    count = sum(x.shape[1] for x in matrices)
    mean = sum(x.sum(axis=1, dtype=np.float64) for x in matrices) / count
    var = sum(((x - mean[:, None]) ** 2).sum(axis=1) for x in matrices) / count
    return torch.from_numpy(mean.astype("float32")), torch.from_numpy(np.sqrt(var).clip(1e-5).astype("float32"))


def windows(matrix, mean, std, *, cmn=False, drop_c0=False, pad_mode="edge", offset=0):
    if cmn or drop_c0:
        matrix = apply_cmn(matrix, drop_c0=drop_c0) if cmn else matrix[1:]
    frames = torch.from_numpy(matrix)
    frames = (frames - mean[:, None]) / std[:, None]
    length = frames.shape[1]
    if offset > 0 and length > WINDOW:
        frames = frames[:, offset:]
        length = frames.shape[1]
    patches, weights = [], []
    for start in range(0, length, WINDOW):
        end = min(start + WINDOW, length)
        patch = frames[:, max(0, end - WINDOW):end]
        if patch.shape[1] < WINDOW:
            pad_len = WINDOW - patch.shape[1]
            if pad_mode == "zero":
                patch = torch.cat((patch, patch.new_zeros((patch.shape[0], pad_len))), dim=1)
            else:
                patch = torch.cat((patch, patch[:, -1:].expand(-1, pad_len)), dim=1)
        patches.append(patch)
        weights.append((end - start) / length)
    return torch.stack(patches).unsqueeze(1), torch.tensor(weights, dtype=torch.float32)


def augment_patches(patches, generator=None):
    """On-the-fly SpecAugment (time + coefficient masking) and light Gaussian jitter."""
    out = patches.clone()
    n, _, c, t = out.shape
    noise = torch.randn(out.shape, generator=generator, dtype=out.dtype) * 0.03
    out = out + noise
    for i in range(n):
        if torch.rand(1, generator=generator).item() < 0.5:
            w = int(torch.randint(4, 13, (1,), generator=generator).item())
            t0 = int(torch.randint(0, max(1, t - w + 1), (1,), generator=generator).item())
            out[i, :, :, t0:t0 + w] = 0.0
        if torch.rand(1, generator=generator).item() < 0.5:
            c0 = int(torch.randint(0, c, (1,), generator=generator).item())
            out[i, :, c0:c0 + 1, :] = 0.0
    return out


class AugmentedRecordingDataset(torch.utils.data.Dataset):
    """Yields randomly shifted and SpecAugmented windows on the fly during training."""

    def __init__(self, matrices, labels, mean, std, *, cmn=False, drop_c0=False,
                 pad_mode="zero", seed=42):
        self.matrices = matrices
        self.labels = labels
        self.mean = mean
        self.std = std
        self.cmn = cmn
        self.drop_c0 = drop_c0
        self.pad_mode = pad_mode
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.matrices)

    def __getitem__(self, idx):
        x = self.matrices[idx]
        max_off = max(0, min(WINDOW // 2, x.shape[1] - WINDOW))
        offset = int(torch.randint(0, max_off + 1, (1,), generator=self.generator).item()) if max_off > 0 else 0
        patches, weights = windows(
            x, self.mean, self.std, cmn=self.cmn, drop_c0=self.drop_c0,
            pad_mode=self.pad_mode, offset=offset,
        )
        patches = augment_patches(patches, generator=self.generator)
        return patches, weights, self.labels[idx]


def collate(recordings):
    patches, weights, labels = zip(*recordings)
    owner = torch.repeat_interleave(torch.arange(len(labels)), torch.tensor([len(p) for p in patches]))
    return torch.cat(patches), torch.cat(weights), owner, torch.tensor(labels)


class CoordConvStatsEncoder(nn.Module):
    """2D CNN encoder with vertical CoordConv channel and temporal mean+std pooling."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=(3, 5), padding=(1, 2)),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Conv2d(16, 24, kernel_size=(3, 5), padding=(1, 2)),
            nn.GroupNorm(6, 24),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(24, 32, kernel_size=(3, 3), padding=(1, 1)),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
        )

    def forward(self, patches):
        b, _, c, t = patches.shape
        coord = torch.linspace(-1.0, 1.0, c, device=patches.device, dtype=patches.dtype)
        coord = coord.view(1, 1, c, 1).expand(b, 1, c, t)
        h = self.conv(torch.cat((patches, coord), dim=1))
        # Temporal statistics pooling (mean + std) preserving 5 vertical bands
        t_mean = h.mean(dim=-1)
        t_std = torch.sqrt(h.var(dim=-1, unbiased=False) + 1e-5)
        if t_mean.shape[-1] != 5:
            t_mean = F.adaptive_avg_pool1d(t_mean, 5)
            t_std = F.adaptive_avg_pool1d(t_std, 5)
        return torch.cat((t_mean, t_std), dim=1).flatten(1)


class RecordingCNN(nn.Module):
    def __init__(self, classes, *, attention=False, breath_supervision=False, arch="v1"):
        super().__init__()
        self.arch = arch
        if arch == "v2":
            self.encoder = CoordConvStatsEncoder()
            embed_dim = 320
            self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(embed_dim, classes))
        else:
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 12, 3, padding=1), nn.GroupNorm(3, 12), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(12, 24, 3, padding=1), nn.GroupNorm(6, 24), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(24, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
                nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
            )
            embed_dim = 128
            self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(embed_dim, classes))
        self.attention = None
        if attention:
            # Keep initialization and dropout RNG for the shared layers paired with the control.
            with torch.random.fork_rng(devices=[]):
                self.attention = nn.Sequential(nn.Linear(embed_dim, 16), nn.Tanh(), nn.Linear(16, 1))
                nn.init.zeros_(self.attention[-1].weight)
                nn.init.zeros_(self.attention[-1].bias)
        self.sound_head = None
        if breath_supervision:
            with torch.random.fork_rng(devices=[]):
                self.sound_head = nn.Linear(embed_dim, 2)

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
