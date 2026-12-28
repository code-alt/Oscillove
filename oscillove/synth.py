"""What a synth has to offer to be generated for. Vital is the first."""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import Tensor

Phrase = Sequence[int]  # MIDI notes, played one after another in equal steps

# Every phrase fills a clip the same way, whichever synth plays it.
CLIP_SECONDS = 4.0
PLAYED_SECONDS = 3.2  # the rest is left for release and reverb
HOLD = 0.85  # share of each step that the note is held


@dataclass(frozen=True)
class Param:
    """One control the generator may change, over the range worth exploring."""

    name: str
    low: float = 0.0
    high: float = 1.0
    neutral: float = 0.0
    rest: float = 0.0  # how often a random patch leaves it at neutral
    values: tuple[float, ...] = ()  # for switches and menus: the allowed settings
    family: bool = False  # a menu of starting points: patches that share its setting are relatives

    def value(self, x: float) -> float:
        """From the 0-1 scale the search works in to the synth's own units."""
        if self.values:
            return self.values[min(int(x * len(self.values)), len(self.values) - 1)]
        return self.low + x * (self.high - self.low)

    def position(self, value: float) -> float:
        if self.values:
            nearest = min(range(len(self.values)), key=lambda i: abs(self.values[i] - value))
            return (nearest + 0.5) / len(self.values)
        return min(max((value - self.low) / (self.high - self.low), 0.0), 1.0)


class Synth(Protocol):
    name: str
    extension: str  # of its preset files
    sample_rate: int
    params: tuple[Param, ...]

    def build(self, vector: Tensor) -> Any:
        """Turn one 0-1 value per param into a preset."""
        ...

    def notes(self, vector: Tensor) -> tuple[int, int]:
        """The lowest and highest note this patch is at home in."""
        ...

    def prior(self, text: str, vectors: Tensor) -> Tensor:
        """(patches,) how much sense each one makes for the text before it is heard, in logits. 0 is best."""
        ...

    def render(self, presets: Sequence[Any], phrases: Sequence[Phrase]) -> Tensor:
        """Play preset i on phrase i. Returns (presets, channels, samples)."""
        ...

    def finish(self, preset: Any, name: str, gain: float) -> Any:
        """Name the preset and turn its output up or down."""
        ...

    def dump(self, preset: Any) -> bytes:
        """The preset as a file the synth can open."""
        ...


def note_times(phrase: Phrase) -> list[tuple[int, float, float]]:
    """(note, start, end) in seconds."""
    step = PLAYED_SECONDS / len(phrase)
    return [(note, i * step, (i + HOLD) * step) for i, note in enumerate(phrase)]


def random_phrase(rng: random.Random, notes: tuple[int, int]) -> list[int]:
    return [rng.randint(*notes) for _ in range(rng.randint(1, 4))]
