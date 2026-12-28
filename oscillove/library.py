"""How thousands of patches sound, so a search can start close to what was asked."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

QUIETEST_PEAK = 0.01  # -40 dBFS. Models ignore level, so a nearly silent patch could otherwise score well.


@dataclass
class Library:
    params: list[str]  # which controls the vectors describe
    vectors: Tensor  # (patches, params), 0-1
    embeddings: Tensor  # (patches, embed_dim), how each one sounds
    labels: Tensor  # (patches, WORDS): 1 applies, 0 does not, 0.5 is open
    family: Tensor  # (patches,) which preset it is a variation of

    @classmethod
    def load(cls, path: str | Path) -> "Library":
        saved = torch.load(path, weights_only=True)
        saved["embeddings"], saved["labels"] = saved["embeddings"].float(), saved["labels"] / 2
        return cls(**saved)
