"""Text to patch: find the closest known patch, repair what is wrong, and refine it by ear if asked."""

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
from .flaws import flaws
from .library import Library
from .loop import MISSED_WORD, UNASKED, Objective, score_patches, search, text_objective
from .prompt import DENIED, Reading, read
from .synth import Phrase, Synth, random_phrase
from .tweak import PRICE, REMEDIES, RESERVED
from .words import WORDS, find_words, judge

FINAL_PEAK = 0.25  # -12 dBFS for one note leaves room for chords
FINALISTS = 5
ENCORES = 3  # new phrases the finalists are judged on
OVERDONE = {"wobbly": "wobble", "harsh": "drive", "noisy": "air", "metallic": ""}  # unwelcome, unless asked for, natural, or its knob is
HIDDEN = 8.0  # logits a starting patch loses when another seed has already had it
ALTERNATIVES = 8  # after this many seeds the starting patches come round again
OTHERS = 5  # how many other patches to try when the closest one is flawed
FLAW = 6.0  # what a pop or a sour note costs, in logits
REFINE = 4  # rounds, when asked to refine
CROSSES = 14  # how many mixes to try for a unique patch
OFF_TARGET = 12.0  # logits it costs to be a whole 100 less or more unique than asked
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
    fixed: tuple[str, ...] = ()  # what was wrong with the closest patch, and no longer is
    unique: int | None = None  # when asked for: how different it sounds from the patch it came from, 0-100


class Generator:
    def __init__(self, checker: Checker, synth: Synth, library: Library):
        if library.params != [param.name for param in synth.params]:
            raise ValueError("the library belongs to a different version")
        if synth.sample_rate != checker.cfg.sample_rate:
            raise ValueError("the synth must render at the checker's sample rate")
        self.checker, self.synth, self.library = checker, synth, library

    def from_text(self, text: str, rounds: int = 0, seed: int = 0, progress: Callable[[int], None] = lambda done: None, unique: float = 0) -> Patch:
        """The closest patch, played once and repaired if something is wrong. More `rounds` then refine it by ear.

        `unique`, from 0 to 1, then mixes in parts of other patches until it sounds that different.
        """
        rng, reading = random.Random(seed), read(text)
        with torch.no_grad():
            wanted = self.checker.backbone.embed_text([reading.text])
            fit = self.checker.match(wanted, self.library.embeddings)[0]
        labels, asked = self.library.labels, find_words(reading.text)
        wrong = (1 - labels[:, [list(WORDS).index(word) for word in asked]]).sum(1)
        wrong = wrong + labels[:, [list(WORDS).index(word) for word in reading.avoid]].sum(1)
        closeness = fit - MISSED_WORD * wrong

        def prior(vectors: Tensor) -> Tensor:
            return self.synth.prior(text, vectors) - HIDDEN * self._in(used, vectors)

        used: set[float] = set()
        closest = self._closest(closeness + prior(self.library.vectors))
        if seed:  # do without the patches that lower seeds start from, so that this one gives something else
            used = set(list(dict.fromkeys(self.library.family[closest].tolist()))[: seed % ALTERNATIVES])
            closest = self._closest(closeness + prior(self.library.vectors))
        start = self._settle(self._lean(self.library.vectors[closest], reading.lean), reading)
        # A cymbal is noisy by nature. Where the closest patches are not, noise is a side effect to avoid.
        usual = dict(zip(WORDS, labels[closest[:NATURE]].mean(0).tolist(), strict=True))
        unwanted = [w for w, knob in OVERDONE.items() if w not in asked and usual[w] < 0.5 and reading.lean.get(knob, 0) <= 0]
        best, fixed = self._repair(start, prior, reading, unwanted)
        notes = self.synth.notes(best)
        phrases = [random_phrase(rng, notes) for _ in range(ENCORES)]
        objective = text_objective(self.checker, text, unwanted)
        twist = (lambda preset: self._twist(preset, closest, notes, reading, unwanted, unique, rng)) if unique else None
        if not rounds:
            return self._finish(text, best[None], objective, phrases, fixed=fixed, twist=twist)
        if self._menu is None:
            pool, limit = start, lambda vectors: vectors
        else:  # another starting point would be another patch, not a better version of this one
            family = self._in({self.synth.params[self._menu].value(float(best[self._menu]))}, self.library.vectors) > 0
            fixed_at = [self._menu, *self._reserved(reading)]

            def limit(vectors: Tensor) -> Tensor:
                vectors = vectors.clone()
                vectors[:, fixed_at] = best[fixed_at]
                return vectors

            pool = limit(torch.cat([best[None], self._lean(self.library.vectors[family], reading.lean)]))
        found = search(objective, self.synth, pool, lambda: random_phrase(rng, notes), prior, rounds, seed=seed, limit=limit, progress=progress)
        finalists = torch.cat([found.vectors[:FINALISTS], best[None]])
        flawed = torch.tensor([FLAW * len(flaw) for flaw, *_ in self._listen(finalists, reading)])
        return self._finish(text, finalists, objective, phrases, lambda vectors: prior(vectors) - flawed, fixed, twist)

    def _repair(
        self, start: Tensor, prior: Callable[[Tensor], Tensor], reading: Reading, unwanted: list[str]
    ) -> tuple[Tensor, tuple[str, ...]]:
        """The first patch if nothing is wrong with it. Otherwise the smallest change that helps, and what it cured."""
        columns, asked = list(WORDS), find_words(reading.text)
        avoid = [*reading.avoid, *(word for word in unwanted if word not in reading.avoid)]

        def judged(heard_all: list[tuple[list[str], Tensor, Tensor]]) -> tuple[Tensor, list[set[str]]]:
            costs, faults = [], []
            for flaw, heard, _ in heard_all:
                missed = {word: 1 - float(heard[columns.index(word)]) for word in asked}
                extra = {word: float(heard[columns.index(word)]) for word in avoid}
                costs.append(FLAW * len(flaw) + MISSED_WORD * sum(missed.values()) + UNASKED * sum(extra.values()))
                faults.append(
                    set(flaw)
                    | {f"not {word}" for word, amount in missed.items() if amount >= 0.5}
                    | {f"too {word}" for word, amount in extra.items() if amount > 0.5}
                )
            return torch.tensor(costs), faults

        _, (wrong,) = judged(self._listen(start[:1], reading))
        if not wrong:
            return start[0], ()
        cures = [REMEDIES.get(fault[4:], {}) if fault.startswith("not ") else DENIED.get(fault[4:], {}) for fault in sorted(wrong)]
        free = {knob for knob in RESERVED if knob not in self._held(reading)} | (PRICE.keys() - RESERVED.keys())
        cures = [cure for cure in ({knob: amount for knob, amount in cure.items() if knob in free} for cure in cures) if cure]
        if len(cures) > 1:  # all of them at once as well
            cures.append({knob: sum(cure.get(knob, 0.0) for cure in cures) for knob in {knob for cure in cures for knob in cure}})
        tries = [start[:1]]
        tries += [self._lean(start[:1], {knob: share * amount for knob, amount in cure.items()}) for cure in cures for share in (0.5, 1)]
        if wrong & {"pops", "out of tune"}:  # no knob cures these, but another patch of the same sound may not have them
            tries.append(start[self._others(start)])
        if len(tries) == 1:
            return start[0], ()
        vectors = torch.cat(tries)
        heard_all = self._listen(vectors, reading)
        costs, faults = judged(heard_all)
        # Words are only ever met or missed. The checker also hears which patch comes closer
        best = int((self._fit(reading, torch.stack([clips for *_, clips in heard_all])) + prior(vectors) - costs).argmax())
        return vectors[best], tuple(sorted(wrong - faults[best]))

    def _listen(self, vectors: Tensor, reading: Reading) -> list[tuple[list[str], Tensor, Tensor]]:
        """Of each patch: its flaws, and how clearly each word applies, and the clips: a long note and a short tune."""
        return self._hear(list(map(self.synth.build, vectors)), list(map(self.synth.notes, vectors)), reading)

    def _hear(self, patches: list[Any], ranges: list[tuple[int, int]], reading: Reading) -> list[tuple[list[str], Tensor, Tensor]]:
        rate, phrases = self.synth.sample_rate, []
        for low, high in ranges:
            middle = min(max(60, low), high) if low <= 60 <= high else (low + high) // 2
            phrases += [[middle], [min(max(middle + step, low), high) for step in (-3, 0, 4, 0)]]
        presets = [preset for preset in patches for _ in range(2)]
        clips = self.synth.render(presets, phrases)
        heard = judge(torch.stack([measure(clip, phrase, rate) for clip, phrase in zip(clips, phrases, strict=True)]))
        found = [flaws(clip, phrase, rate) for clip, phrase in zip(clips, phrases, strict=True)]
        sour = {"detuned", "wobbly", "vibrato"} & set(reading.text.split()) or reading.lean.get("wobble", 0) > 0
        return [
            (sorted({flaw for flaw in found[i] + found[i + 1] if not (sour and flaw == "out of tune")}), heard[i : i + 2].mean(0), clips[i : i + 2])
            for i in range(0, len(clips), 2)
        ]

    @torch.no_grad()
    def _twist(
        self, preset: Any, closest: Tensor, notes: tuple[int, int], reading: Reading, unwanted: list[str], unique: float, rng: random.Random
    ) -> tuple[Any, int]:
        """The mix that comes nearest to the asked uniqueness while it still fits the text, and its score.

        100 is as far from the original as two unrelated patches of the library are from each other on average.
        """
        pool = closest.tolist() + [rng.randrange(len(self.library.vectors)) for _ in range(round(len(closest) * unique))]
        mixes = [preset]
        for _ in range(CROSSES):
            mixes.append(self.synth.cross(preset, self.library.vectors[rng.choice(pool)], rng.uniform(unique / 2, 1), rng))
        heard_all = self._hear(mixes, [notes] * len(mixes), reading)
        clips = torch.stack([clips for *_, clips in heard_all])
        sound = self.checker.backbone.embed_audio(clips.flatten(0, 1)).reshape(*clips.shape[:2], -1)
        gaps = (1 - torch.cosine_similarity(sound, sound[:1], dim=-1)).mean(1)
        some = self.library.embeddings[torch.randperm(len(self.library.embeddings), generator=torch.Generator().manual_seed(0))[:400]]
        usual = float((1 - torch.cosine_similarity(some[:200], some[200:], dim=-1)).mean())
        scores = (gaps / usual).clamp(0, 1)
        columns, asked = list(WORDS), find_words(reading.text)
        costs = torch.tensor([
            FLAW * len(flaw) + MISSED_WORD * sum(1 - float(heard[columns.index(word)]) for word in asked)
            + UNASKED * sum(float(heard[columns.index(word)]) for word in {*reading.avoid, *unwanted})
            for flaw, heard, _ in heard_all
        ])  # fmt: skip
        best = int((self._fit(reading, clips) - costs - OFF_TARGET * (scores - unique).abs()).argmax())
        return mixes[best], round(100 * float(scores[best]))

    @torch.no_grad()
    def _fit(self, reading: Reading, clips: Tensor) -> Tensor:
        """(patches, takes, channels, samples) -> how well each patch fits the text to the checker, in logits."""
        backbone = self.checker.backbone
        fit = self.checker.match(backbone.embed_text([reading.text]), backbone.embed_audio(clips.flatten(0, 1)))[0]
        return fit.reshape(clips.shape[:2]).mean(1)

    @property
    def _menu(self) -> int | None:
        return next((i for i, param in enumerate(self.synth.params) if param.family), None)

    def _held(self, reading: Reading) -> list[str]:
        """The knobs that nothing in the text gives a reason to turn."""
        asked = find_words(reading.text)
        return [knob for knob, words in RESERVED.items() if not reading.lean.get(knob) and not any(word in asked for word in words)]

    def _reserved(self, reading: Reading) -> list[int]:
        held = self._held(reading)
        return [i for i, param in enumerate(self.synth.params) if param.name in held]

    def _settle(self, vectors: Tensor, reading: Reading) -> Tensor:
        """Library patches come with random settings. Where those change what the sound is, go by the text instead."""
        vectors, asked = vectors.clone(), find_words(reading.text)
        for i, param in enumerate(self.synth.params if self._menu is not None else ()):
            if param.name in RESERVED and not any(word in asked for word in RESERVED[param.name]):
                vectors[:, i] = param.position(param.neutral + reading.lean.get(param.name, 0))
        return vectors

    def _others(self, start: Tensor) -> list[int]:
        """The next few starting points, one row each."""
        if self._menu is None:
            return list(range(1, min(1 + OTHERS, len(start))))
        first: dict[float, int] = {}
        for i, x in enumerate(start[:, self._menu].tolist()):
            first.setdefault(self.synth.params[self._menu].value(x), i)
        return list(first.values())[1 : 1 + OTHERS]

    def _lean(self, vectors: Tensor, lean: dict[str, float]) -> Tensor:
        """Turn the knobs that the text hints at, on every starting patch."""
        moved = vectors.clone()
        for i, param in enumerate(self.synth.params):
            if param.name in lean:
                moved[:, i] += param.position(param.neutral + lean[param.name]) - param.position(param.neutral)
        return moved.clamp(0, 1)

    def _in(self, families: set[float], vectors: Tensor) -> Tensor:
        """(vectors,) 1 for patches bred from one of these starting points."""
        menu = self._menu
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
        self, name: str, finalists: Tensor, objective: Objective, phrases: list[Phrase],
        prior: Callable[[Tensor], Tensor] = lambda vectors: torch.zeros(len(vectors)),
        fixed: tuple[str, ...] = (), twist: Callable[[Any], tuple[Any, int]] | None = None,
    ) -> Patch:
        """Pick the finalist that holds up best on new phrases, set its level and check it once more."""
        best = 0
        if len(finalists) > 1:
            scores = sum(score_patches(objective, self.synth, finalists, phrase) for phrase in phrases)
            best = int((scores / len(phrases) + prior(finalists)).argmax())
        preset, unique = self.synth.build(finalists[best]), None
        if twist:
            preset, unique = twist(preset)
        peak = float(self.synth.render([preset], phrases[:1]).abs().max())
        preset = self.synth.finish(preset, name, FINAL_PEAK / max(peak, 1e-6))

        clips = self.synth.render([preset] * len(phrases), phrases)
        rate = self.synth.sample_rate
        checks = self.checker.check_all(name, list(clips), rate)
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
            fixed=fixed,
            unique=unique,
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
