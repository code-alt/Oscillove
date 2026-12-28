"""Small heads on top of the embeddings, plus the calibration that makes their percentages mean something."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Calibrator(nn.Module):
    """Platt scaling: turns raw logits into probabilities."""

    def __init__(self, size: int = 1):
        super().__init__()
        self.register_buffer("log_scale", torch.zeros(size))
        self.register_buffer("bias", torch.zeros(size))
        self.register_buffer("fitted", torch.tensor(False))

    def forward(self, logits: Tensor) -> Tensor:
        return torch.sigmoid(logits * self.log_scale.exp() + self.bias)


class Standardize(nn.Module):
    """Centers embeddings. Pretrained ones all point roughly the same way, which hides the differences."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(embed_dim))
        self.register_buffer("std", torch.tensor(1.0))

    def forward(self, embeddings: Tensor) -> Tensor:
        return (embeddings - self.mean) / self.std


class Adapter(nn.Module):
    """Nudges a pretrained embedding towards synth sounds. Starts out changing nothing but the center."""

    def __init__(self, embed_dim: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.standardize = Standardize(embed_dim)
        self.nudge = nn.Sequential(
            nn.Linear(embed_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, embed_dim)
        )
        nn.init.zeros_(self.nudge[-1].weight)
        nn.init.zeros_(self.nudge[-1].bias)

    def forward(self, embeddings: Tensor) -> Tensor:
        centered = self.standardize(embeddings)
        return F.normalize(centered + self.nudge(centered), dim=-1)

    def original(self, embeddings: Tensor) -> Tensor:
        return F.normalize(self.standardize(embeddings), dim=-1)


class MatchHead(nn.Module):
    """Logit for "this text describes this sound", for every text/audio pair."""

    ORIGINAL = 6.0  # weight of the untouched embeddings, which know words the training never covers

    def __init__(self, embed_dim: int):
        super().__init__()
        self.text = Adapter(embed_dim)
        self.audio = Adapter(embed_dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.bias = nn.Parameter(torch.tensor(-3.0))
        self.calibrator = Calibrator()

    def forward(self, text: Tensor, audio: Tensor) -> Tensor:
        taught = self.log_scale.exp() * self.text(text) @ self.audio(audio).T + self.bias
        return taught + self.ORIGINAL * self.text.original(text) @ self.audio.original(audio).T  # (texts, clips)


class LabelHead(nn.Module):
    """One independent logit per label. Reads embeddings only, so it never touches the encoder."""

    def __init__(self, embed_dim: int, labels: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.standardize = Standardize(embed_dim)
        self.layers = nn.Sequential(
            nn.Linear(embed_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, labels)
        )
        self.calibrator = Calibrator(labels)

    def forward(self, embedding: Tensor) -> Tensor:
        return self.layers(self.standardize(embedding))
