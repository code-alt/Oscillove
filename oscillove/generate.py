"""Text to patch: find the closest known patches, then refine them by ear."""

import random
import re
import wave
from collections.abc import Callable
from dataclasses import dataclass
from itertools import chain, count
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .acoustics import measure
from .checker import Checker, CheckResult
from .library import Library
from .loop import MISSED_WORD, Found, Objective, score_patches, search, text_objective
from .prompt import read
from .synth import Phrase, Synth, random_phrase
from .words import WORDS, find_words, judge

FINAL_PEAK = 0.25  # -12 dBFS for one note leaves room for chords
FINALISTS = 5
ENCORES = 3  # new phrases the finalists are judged on
OVERDONE = {"wobbly": "wobble", "harsh": "drive", "noisy": "air", "metallic": ""}  # unwelcome, unless asked for, natural, or its knob is
HIDDEN = 8.0  # logits a starting patch loses when another seed has already had it
ALTERNATIVES = 8  # after this many seeds the starting patches come round again
NATURE = 8  # how many of the closest patches say what is natural


@dataclass(frozen=True)
class Patch:
    name: str
    preset: Any
    audio: Tensor  # (channels, samples), a phrase the search never used
    sample_rate: int
    match: float  # the checker's verdict, averaged over new phrases
    check: CheckResult  # its details for `audio`
    measured: dict[str, bool | None]  # asked words confirmed by measurement alone. None: borderline


class Generator:
    def __init__(self, checker: Checker, synth: Synth, library: Library):
        if library.params != [param.name for param in synth.params]:
            raise ValueError("the library belongs to a different version")
        if synth.sample_rate != checker.cfg.sample_rate:
            raise ValueError("the synth must render at the checker's sample rate")
        self.checker, self.synth, self.library = checker, synth, library

    def from_text(self, text: str, rounds: int = 4, seed: int = 0, progress: Callable[[int], None] = lambda done: None) -> Patch:
        rng, reading = random.Random(seed), read(text)
        with torch.no_grad():
            wanted = self.checker.backbone.embed_text([reading.text])
            closeness = self.checker.match(wanted, self.library.embeddings)[0]
        labels, asked = self.library.labels, find_words(reading.text)
        wrong = (1 - labels[:, [list(WORDS).index(word) for word in asked]]).sum(1)
        wrong = wrong + labels[:, [list(WORDS).index(word) for word in reading.avoid]].sum(1)
        closeness = closeness - MISSED_WORD * wrong

        def prior(vectors: Tensor) -> Tensor:
            return self.synth.prior(text, vectors) - HIDDEN * self._in(used, vectors)

        used: set[float] = set()
        closest = self._closest(closeness + prior(self.library.vectors))
        if seed:  # do without the patches that lower seeds start from, so that this one gives something else
            used = set(list(dict.fromkeys(self.library.family[closest].tolist()))[: seed % ALTERNATIVES])
            closest = self._closest(closeness + prior(self.library.vectors))
        start = self._lean(self.library.vectors[closest], reading.lean)
        notes = self.synth.notes(start[0])
        # A cymbal is noisy by nature. Where the closest patches are not, noise is a side effect to avoid.
        usual = dict(zip(WORDS, labels[closest[:NATURE]].mean(0).tolist(), strict=True))
        unwanted = [w for w, knob in OVERDONE.items() if w not in asked and usual[w] < 0.5 and reading.lean.get(knob, 0) <= 0]
        objective = text_objective(self.checker, text, unwanted)
        found = search(objective, self.synth, start, lambda: random_phrase(rng, notes), prior, rounds, seed=seed, progress=progress)
        return self._finish(text, found, objective, [random_phrase(rng, notes) for _ in range(ENCORES)], prior)

    def _lean(self, vectors: Tensor, lean: dict[str, float]) -> Tensor:
        """Turn the knobs that the text hints at, on every starting patch."""
        moved = vectors.clone()
        for i, param in enumerate(self.synth.params):
            if param.name in lean:
                moved[:, i] += param.position(param.neutral + lean[param.name]) - param.position(param.neutral)
        return moved.clamp(0, 1)

    def _in(self, families: set[float], vectors: Tensor) -> Tensor:
        """(vectors,) 1 for patches bred from one of these starting points."""
        menu = next((i for i, param in enumerate(self.synth.params) if param.family), None)
        if menu is None or not families:
            return torch.zeros(len(vectors))
        param = self.synth.params[menu]
        return torch.tensor([float(param.value(x) in families) for x in vectors[:, menu].tolist()])

    def _closest(self, closeness: Tensor, count: int = 40) -> Tensor:
        """The best patches, at most two per family so the search starts out varied."""
        picked, seen = [], {}
        for index in closeness.argsort(descending=True).tolist():
            family = int(self.library.family[index])
            if seen.get(family, 0) < 2:
                seen[family] = seen.get(family, 0) + 1
                picked.append(index)
            if len(picked) == count:
                break
        return torch.tensor(picked)

    def _finish(
        self, name: str, found: Found, objective: Objective, phrases: list[Phrase],
        prior: Callable[[Tensor], Tensor] = lambda vectors: torch.zeros(len(vectors)),
    ) -> Patch:
        """Pick the finalist that holds up best on new phrases, set its level and check it once more."""
        finalists = found.vectors[:FINALISTS]
        scores = sum(score_patches(objective, self.synth, finalists, phrase) for phrase in phrases)
        scores = scores / len(phrases) + prior(finalists)
        preset = self.synth.build(finalists[int(scores.argmax())])
        peak = float(self.synth.render([preset], phrases[:1]).abs().max())
        preset = self.synth.finish(preset, name, FINAL_PEAK / max(peak, 1e-6))

        clips = self.synth.render([preset] * len(phrases), phrases)
        rate = self.synth.sample_rate
        checks = [self.checker.check(name, clip, rate) for clip in clips]
        verdicts = judge(torch.stack([measure(clip, p, rate) for clip, p in zip(clips, phrases, strict=True)]))
        average = dict(zip(WORDS, verdicts.mean(0).tolist(), strict=True))
        return Patch(
            name=name,
            preset=preset,
            audio=clips[0],
            sample_rate=rate,
            match=sum(check.match for check in checks) / len(checks),
            check=checks[0],
            measured={word: _verdict(average[word]) for word in find_words(read(name).text)}
            | {f"not {word}": _verdict(1 - average[word]) for word in read(name).avoid},
        )


def _verdict(share: float) -> bool | None:
    return True if share > 0.6 else False if share < 0.4 else None


def save(patch: Patch, synth: Synth, folder: str | Path) -> tuple[Path, Path]:
    """Write the preset and a recording of it, next to any earlier ones."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^a-z0-9]+", "-", patch.name.lower()).strip("-")[:60] or "patch"
    taken = {file.stem for file in folder.iterdir()}
    stem = next(name for name in chain([stem], (f"{stem}-{i}" for i in count(2))) if name not in taken)
    preset, recording = folder / f"{stem}{synth.extension}", folder / f"{stem}.wav"
    preset.write_bytes(synth.dump(patch.preset))
    with wave.open(str(recording), "wb") as file:
        file.setnchannels(patch.audio.shape[0])
        file.setsampwidth(2)
        file.setframerate(patch.sample_rate)
        file.writeframes((patch.audio.clamp(-1, 1) * 32767).short().T.contiguous().numpy().tobytes())
    return preset, recording
