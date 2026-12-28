"""Flaws that need no taste to hear: a pop when a note ends, a note that is off pitch, or one smeared around it."""

import torch
from torch import Tensor

from .synth import Phrase, note_times

POP = (2.5, 0.3)  # how much bigger the jump in the wave is than any just before, and its size next to the loudness
SOUR = 30.0  # cents away from the note
SMEAR = 21.0  # cents that a partial spreads around its pitch. Rich detuning stays below this, seasickness does not
FADED = 0.001  # -30 dB
CLEAR = 0.6  # share of the energy that must sit on the note's partials before its tuning means anything


def flaws(audio: Tensor, phrase: Phrase, sample_rate: int) -> list[str]:
    """(channels, samples) of one phrase -> what is wrong with it, if anything."""
    growth, size = pop(audio.float(), phrase, sample_rate)
    found = ["pops"] if growth > POP[0] and size > POP[1] else []
    off, smear, clear = tuning(audio.float(), phrase, sample_rate)
    if clear > CLEAR and (abs(off) > SOUR or smear > SMEAR):
        found.append("out of tune")
    return found


def pop(audio: Tensor, phrase: Phrase, sample_rate: int) -> tuple[float, float]:
    """The jump from one sample to the next as the last note is let go. Earlier notes have another starting there."""
    jumps = audio.diff(dim=1).abs().amax(0)
    end = round(note_times(phrase)[-1][2] * sample_rate)
    before, during = (float(jumps[end + round(a * sample_rate) : end + round(b * sample_rate)].max()) for a, b in ((-0.07, -0.005), (-0.002, 0.03)))
    loudness = float(audio.square().mean().sqrt()) + 1e-9
    return during / (before + 1e-3 * loudness), during / loudness


def tuning(audio: Tensor, phrase: Phrase, sample_rate: int) -> tuple[float, float, float]:
    """Of the longest note: cents off, cents of smear, and how much of the sound is on its partials at all."""
    note, start, end = max(note_times(phrase), key=lambda row: row[2] - row[1])
    held = audio[:, round((start + 0.3) * sample_rate) : round(end * sample_rate)]
    if held.shape[1] < sample_rate:  # too short to tell a few cents apart
        return 0.0, 0.0, 0.0
    first, *_, last = held.square().sum(0).chunk(4)
    if last.mean() < FADED * first.mean():  # a drum: its pitch falls, and is gone before it could sound wrong
        return 0.0, 0.0, 0.0
    size = 2 * held.shape[1]
    power = torch.fft.rfft(held * torch.hann_window(held.shape[1]), size).abs().square().sum(0)
    step, root = sample_rate / size, 440 * 2 ** ((note - 69) / 12)
    total, energy, offs, smears = power[round(40 / step) :].sum() + 1e-12, [], [], []
    for partial in (0.5, 1, 2, 3, 4, 6, 8):
        bins = torch.arange(int(partial * root * 0.955 / step), int(partial * root * 1.047 / step) + 1)
        here, cents = power[bins], 1200 * torch.log2(bins * step / (partial * root))
        middle = (here * cents).sum() / (here.sum() + 1e-12)
        energy.append(here.sum())
        offs.append(middle)
        smears.append((here * (cents - middle).abs()).sum() / (here.sum() + 1e-12))
    weight = torch.stack(energy)
    off, smear = (float((torch.stack(part) * weight).sum() / (weight.sum() + 1e-12)) for part in (offs, smears))
    return off, smear, float(weight.sum() / total)
