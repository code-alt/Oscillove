"""The patches every search starts from, one zip of them."""

import base64
import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

from .preset import VitalPreset
from .words import stands_in, tokens

WEIGHTS = Path(__file__).parent / "weights"
# Words that say what a sound is for rather than what it is. "Flute pad" should start from a flute.
BROAD = set("ambient analog arp bass big deep digital drum electric electronic lead pad pluck stab string synth tremolo".split())
SKIPPED = set(
    "a an and basic beautiful dnb for fx full in inspired instrument intro key music nice of on one patch preset remake sound "
    "standard style that the to v with your".split()
)
SPARE = 0.9  # what a name counts for a patch that is not our first choice for it
LOOSE = 0.6  # what a word in a preset's title counts, next to a name chosen for it
BYTES = {"wave_data": 4, "samples": 2, "samples_stereo": 2}  # per number


@dataclass(frozen=True)
class Seed:
    name: str
    names: tuple[str, ...]  # exact ways to ask for it. Empty: go by the words of its name
    notes: tuple[int, int]  # the range it is at home in
    spare: bool = False  # only when the best one is taken


@cache
def index() -> dict:
    """`names`: every way to ask for a sound by name. `presets`: one row for each patch."""
    with ZipFile(WEIGHTS / "presets.zip") as file:
        return json.loads(file.read("index.json"))


class Presets(Sequence[Seed]):
    def __init__(self):
        self.file = ZipFile(WEIGHTS / "presets.zip")
        self.rows = [Seed(row["name"], tuple(row["names"]), tuple(row["notes"]), row["spare"]) for row in index()["presets"]]
        self.preset = lru_cache(256)(self._preset)
        self._data = lru_cache(256)(self._read)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Seed:
        return self.rows[i]

    def named(self, text: str) -> Tensor:
        """(presets,) how much of the text each one's name covers. Broad words count for less."""
        words = tokens(text)
        return torch.tensor([_covered(seed, words) for seed in self.rows])

    def _preset(self, i: int) -> VitalPreset:
        return VitalPreset(json.loads(self.file.read(f"{i}.json"), object_hook=self._fill))

    def _fill(self, part: dict) -> dict:
        """Waves and samples are stored once each, however many patches use them."""
        for key in BYTES.keys() & part.keys():
            if part[key].startswith("@"):
                part[key] = self._data(part[key][1:], BYTES[key])
        return part

    def _read(self, number: str, width: int) -> str:
        columns = np.frombuffer(self.file.read(f"data/{number}"), np.uint8).reshape(width, -1)
        return base64.b64encode(columns.T.tobytes()).decode()


def _covered(seed: Seed, words: list[str]) -> float:
    if not seed.names:
        return LOOSE * sum(map(_weight, set(tokens(seed.name)) & set(words) - SKIPPED))
    found = {word for name in seed.names if stands_in(tokens(name), words) for word in tokens(name)}
    return (SPARE if seed.spare else 1) * sum(map(_weight, found))


def _weight(word: str) -> float:
    return 0.4 if word in BROAD else 1.0
