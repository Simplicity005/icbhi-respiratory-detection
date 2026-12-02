"""Pretrained MobileNetV3-Small + Gated Attention MIL on 3-channel (Log-Mel, Delta, Delta2) spectrograms."""

import librosa
import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

WINDOW = 128


def to_3ch_spectrogram(logmel):
    """Build (3, 40, T) array: [log-mel, delta, delta2].
    Delta channels are mathematically invariant to static stethoscope channel offsets.
    """
    width = min(9, logmel.shape[1] if logmel.shape[1] % 2 == 1 else max(3, logmel.shape[1] - 1))
    if logmel.shape[1] < 3:
        d1 = np.zeros_like(logmel)
        d2 = np.zeros_like(logmel)
    else:
        d1 = librosa.feature.delta(logmel, width=width, order=1)
        d2 = librosa.feature.delta(logmel, width=width, order=2)
    return np.stack((logmel, d1, d2), axis=0).astype("float32")


def channel_stats(specs):
    """Per-channel, per-frequency-bin mean and std over training frames -> (3, F)."""
    count = sum(s.shape[2] for s in specs)
    mean = sum(s.sum(axis=2, dtype=np.float64) for s in specs) / count
    var = sum(((s - mean[:, :, None]) ** 2).sum(axis=2) for s in specs) / count
    return (
        torch.from_numpy(mean.astype("float32")),
        torch.from_numpy(np.sqrt(var).clip(1e-5).astype("float32")),
    )


def windows_3ch(spec, mean, std, *, offset=0):
    """Slice a (3, F, T) spectrogram into (N, 3, F, 128) windows and duration weights."""
    frames = torch.from_numpy(spec)
    frames = (frames - mean[:, :, None]) / std[:, :, None]
    length = frames.shape[2]
    if offset > 0 and length > WINDOW:
        frames = frames[:, :, offset:]
        length = frames.shape[2]
    patches, weights = [], []
    for start in range(0, length, WINDOW):
        end = min(start + WINDOW, length)
        patch = frames[:, :, max(0, end - WINDOW):end]
        if patch.shape[2] < WINDOW:
            pad = patch.new_zeros((patch.shape[0], patch.shape[1], WINDOW - patch.shape[2]))
            patch = torch.cat((patch, pad), dim=2)
        patches.append(patch)
        weights.append((end - start) / length)
    return torch.stack(patches), torch.tensor(weights, dtype=torch.float32)


def augment_3ch(patches, generator=None):
    """Device-invariant spectral-tilt (random EQ) + SpecAugment + light Gaussian jitter."""
    out = patches.clone()
    n, _, f, t = out.shape
    freq_axis = torch.linspace(-1.0, 1.0, f, dtype=out.dtype).view(1, f, 1)
    # Random spectral tilt + gain on log-mel channel (simulates stethoscope EQ variation)
    slope = (torch.rand(n, 1, 1, generator=generator) * 0.7 - 0.35)
    gain = (torch.rand(n, 1, 1, generator=generator) * 0.5 - 0.25)
    out[:, 0] = out[:, 0] + slope * freq_axis + gain
    out = out + torch.randn(out.shape, generator=generator, dtype=out.dtype) * 0.03
    for i in range(n):
        if torch.rand(1, generator=generator).item() < 0.6:
            w = int(torch.randint(4, 15, (1,), generator=generator).item())
            t0 = int(torch.randint(0, max(1, t - w + 1), (1,), generator=generator).item())
            out[i, :, :, t0:t0 + w] = 0.0
        if torch.rand(1, generator=generator).item() < 0.6:
            h = int(torch.randint(1, 5, (1,), generator=generator).item())
            f0 = int(torch.randint(0, max(1, f - h + 1), (1,), generator=generator).item())
            out[i, :, f0:f0 + h, :] = 0.0
    return out


class AugmentedSpecDataset(torch.utils.data.Dataset):
    def __init__(self, specs, labels, mean, std, *, seed=42):
        self.specs = specs
        self.labels = labels
        self.mean = mean
        self.std = std
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, idx):
        s = self.specs[idx]
        max_off = max(0, min(WINDOW // 2, s.shape[2] - WINDOW))
        offset = int(torch.randint(0, max_off + 1, (1,), generator=self.generator).item()) if max_off > 0 else 0
        patches, weights = windows_3ch(s, self.mean, self.std, offset=offset)
        patches = augment_3ch(patches, generator=self.generator)
        return patches, weights, self.labels[idx]


def collate(recordings):
    patches, weights, labels = zip(*recordings)
    owner = torch.repeat_interleave(torch.arange(len(labels)), torch.tensor([len(p) for p in patches]))
    return torch.cat(patches), torch.cat(weights), owner, torch.tensor(labels)


class PretrainedMIL2D(nn.Module):
    """Pretrained MobileNetV3-Small (frequency-preserving strides) + Gated Attention MIL."""

    def __init__(self, classes=3, *, pretrained=True, freeze_stages=4, preserve_freq=True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        if preserve_freq:
            # Reduce vertical stride from 32x -> 16x so 40 mel bins keep 3 freq bands instead of 1.
            self.features[1].block[0][0].stride = (1, 2)
            self.pool = nn.AdaptiveAvgPool2d((2, 1))
            embed_dim = 576 * 2
        else:
            self.pool = nn.AdaptiveAvgPool2d(1)
            embed_dim = 576
        for idx, block in enumerate(self.features):
            if idx < freeze_stages:
                for p in block.parameters():
                    p.requires_grad = False
        # Gated Attention MIL (Ilse et al., 2018)
        self.attn_v = nn.Linear(embed_dim, 64)
        self.attn_u = nn.Linear(embed_dim, 64)
        self.attn_w = nn.Linear(64, 1)
        nn.init.zeros_(self.attn_w.weight)
        nn.init.zeros_(self.attn_w.bias)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(0.35),
            nn.Linear(embed_dim, classes),
        )

    def pooled_embedding(self, patches, weights, owner, recording_count):
        h = self.pool(self.features(patches)).flatten(1)
        gate = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))
        scores = self.attn_w(gate).flatten() + weights.clamp_min(1e-6).log()
        maxima = scores.new_full((recording_count,), -torch.inf)
        maxima.scatter_reduce_(0, owner, scores.detach(), reduce="amax")
        mass = (scores - maxima[owner]).exp()
        totals = mass.new_zeros(recording_count).index_add_(0, owner, mass)
        attn_weights = mass / totals[owner]
        pooled = h.new_zeros((recording_count, h.shape[1]))
        pooled.index_add_(0, owner, h * attn_weights[:, None])
        return pooled

    def forward(self, patches, weights, owner, recording_count):
        return self.classifier(self.pooled_embedding(patches, weights, owner, recording_count))
