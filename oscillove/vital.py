"""Vital as a Synth: picks a complete patch, adjusts it, and plays it through the real plugin."""

import os
import random
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from .preset import VitalPreset
from .presets import Presets
from .prompt import read
from .synth import Param, Phrase
from .tweak import KNOBS, PRICE, complete, cross, straying, tweak
from .vst import VstHost, vstpreset
from .words import WORDS, find_words

PLACES = (
    "C:/Program Files/Common Files/VST3/Vital.vst3", "/Library/Audio/Plug-Ins/VST3/Vital.vst3", "~/Library/Audio/Plug-Ins/VST3/Vital.vst3",
    "~/.vst3/Vital.vst3", "/usr/lib/vst3/Vital.vst3", "/usr/local/lib/vst3/Vital.vst3",
)  # fmt: skip
CLASS_ID = "56535456697461766974616C00000000"
# What it costs, in logits, to start from a patch unlike the sound a text names. More than the checker can make up
# for: an organ patch is known to resemble one, while an unrelated patch that scores well has mostly fooled it.
UNNAMED = 20.0
ATTACK = 10  # times the price of changing how a named sound starts, unless the text asks for that


class Vital:
    """The installed plugin. Without seeds it can only play presets, not make them."""

    name = "vital"
    extension = ".vital"

    def __init__(self, seeds: Presets | None = None, plugin: str | Path | None = None, workers: int | None = None):
        self.seeds = seeds
        self.params = (Param("seed", values=tuple(range(len(seeds))), family=True), *KNOBS) if seeds else ()
        self.host = VstHost(plugin or find_plugin(), workers=workers)
        self.sample_rate = self.host.sample_rate

    def build(self, vector: Tensor) -> VitalPreset:
        seed, *knobs = (param.value(x) for param, x in zip(self.params, vector.tolist(), strict=True))
        values = {param.name: value for param, value in zip(KNOBS, knobs, strict=True)}
        return complete(tweak(self.seeds.preset(seed), values))

    def cross(self, preset: VitalPreset, donor: Tensor, amount: float, rng: random.Random) -> VitalPreset:
        return cross(preset, self.seeds.preset(self._seed(donor)), amount, rng)

    def notes(self, vector: Tensor) -> tuple[int, int]:
        return self.seeds[self._seed(vector)].notes

    def prior(self, text: str, vectors: Tensor) -> Tensor:
        """Named sounds should start from a patch of that sound, and stay close to it."""
        reading = read(text)
        named = self.seeds.named(reading.text)
        best = named.max().clamp(min=1e-6)
        known = best.clamp(max=1)
        fit = -UNNAMED * known * (1 - named / best)
        prices = dict(PRICE)
        if not any("attack" in WORDS[word] for word in find_words(reading.text)):
            prices["attack"] *= 1 + (ATTACK - 1) * float(known)
        # A patch made to be the named sound is right as it is, so changing it costs double.
        return fit[[self._seed(vector) for vector in vectors]] - (1 + known) * straying(vectors[:, 1:], prices, reading.lean)

    def render(self, presets: Sequence[VitalPreset], phrases: Sequence[Phrase]) -> Tensor:
        return self.host.render([state(preset) for preset in presets], phrases)

    def finish(self, preset: VitalPreset, name: str, gain: float) -> VitalPreset:
        # Vital stores its volume as (dB + 80) squared.
        decibels = preset["volume"] ** 0.5 - 80 + 20 * float(torch.tensor(gain).log10())
        volume = min(max(decibels + 80, 0.0), 86.0) ** 2  # 6 dB is the most it can add
        return VitalPreset(preset.data | {"preset_name": name}).change({"volume": volume})

    def dump(self, preset: VitalPreset) -> bytes:
        return preset.dump()

    def close(self) -> None:
        self.host.close()

    def _seed(self, vector: Tensor) -> int:
        return int(self.params[0].value(float(vector[0])))


def find_plugin() -> Path:
    """Where Vital is installed. The VITAL_PLUGIN environment variable overrides the usual places."""
    chosen = os.environ.get("VITAL_PLUGIN")
    places = [Path(place).expanduser() for place in ([chosen] if chosen else PLACES)]
    found = next((place for place in places if place.exists()), None)
    if not found:
        where = f"at {chosen}" if chosen else "in the usual places"
        raise FileNotFoundError(f"Vital's VST3 plugin is not {where}. Get it at https://vital.audio, or set VITAL_PLUGIN to its path.")
    return found


def state(preset: VitalPreset) -> bytes:
    """What Vital expects from a host: the preset JSON as its component state."""
    return vstpreset(CLASS_ID, preset.dump() + b"\0")
