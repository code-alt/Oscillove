"""Measures a rendered phrase: how fast it speaks, how it fades, how bright, noisy or in tune it is."""

import torch
from torch import Tensor

from .synth import Phrase, note_times

FRAME = 0.01  # seconds between loudness readings
MEASURES = (
    "attack",  # seconds until a note is within 3 dB of its peak
    "held",  # dB below its peak that a note has fallen to when it is released
    "tail",  # dB below the peak half a second after the last release
    "centroid",  # Hz, the balance point of the spectrum
    "low",  # share of energy below 200 Hz
    "high",  # share of energy above 3 kHz
    "noise",  # 0 for clear partials, 1 for white noise
    "purity",  # share of energy in the strongest partial
    "harmonic",  # 1 when the wave repeats at the pitch played, lower when inharmonic or noisy
    "wobble",  # dB of loudness or tone movement while a note is held
)


def measure(audio: Tensor, phrase: Phrase, sample_rate: int) -> Tensor:
    """(channels, samples) -> one value per entry in MEASURES."""
    power = audio.float().square().mean(0)
    hop = round(FRAME * sample_rate)
    loudness = 10 * torch.log10(power[: len(power) // hop * hop].reshape(-1, hop).mean(1) + 1e-9)
    peak = loudness.max()

    window = 4096
    hann = torch.hann_window(window)
    frames = torch.stft(audio.float(), window, window // 4, window=hann, center=True, return_complex=True)
    spectrum = frames.abs().square().mean(0)  # (bins, frames)
    freqs = torch.fft.rfftfreq(window, 1 / sample_rate)
    rate = sample_rate / (window // 4)

    attacks, helds, wobbles = [], [], []
    for _, start, end in note_times(phrase):
        note = loudness[round(start / FRAME) : round(end / FRAME)]
        smooth = torch.nn.functional.avg_pool1d(note[None], 3, 1, 1, count_include_pad=False)[0]
        loud = smooth.max()
        attacks.append(float((smooth >= loud - 3).nonzero()[0]) * FRAME)
        helds.append(float(smooth[-6:].mean() - loud))
        body = spectrum[:, round((start + 0.1 * (end - start)) * rate) : round(end * rate)]
        wobbles.append(_movement(body, freqs))

    played = spectrum.sum(1)
    total = played.sum() + 1e-12
    audible = (freqs > 60) & (freqs < 12_000)
    band = spectrum[audible][:, spectrum.sum(0) > spectrum.sum(0).max() * 1e-3] + 1e-12
    flatness = (band.log().mean(0).exp() / band.mean(0)).median()
    strongest = band.argmax(0)
    near = (torch.arange(len(band))[:, None] - strongest).abs() <= 4
    purity = ((band * near).sum(0) / band.sum(0)).median()
    amplitude = spectrum.sqrt().sum(1)
    after = round((note_times(phrase)[-1][2] + 0.5) / FRAME)
    return torch.tensor([
        _median(attacks),
        _median(helds),
        float(loudness[after : after + 10].mean() - peak),
        float((freqs * amplitude).sum() / (amplitude.sum() + 1e-12)),
        float(played[freqs < 200].sum() / total),
        float(played[freqs > 3000].sum() / total),
        float(flatness),
        float(purity),
        _median([_repeats(audio.float().mean(0), n, s, sample_rate) for n, s, _ in note_times(phrase)]),
        _median(wobbles),
    ])


def _movement(body: Tensor, freqs: Tensor) -> float:
    """How far the spectrum swings around its own trend, in dB."""
    if body.shape[1] < 8:
        return 0.0
    edges = [(60, 400), (400, 1500), (1500, 6000)]
    swings = []
    for low, high in edges:
        level = body[(freqs >= low) & (freqs < high)].sum(0)
        if level.sum() < body.sum() * 0.02:
            continue
        level = 10 * torch.log10(level + level.max() * 1e-4)
        time = torch.linspace(-1, 1, len(level))
        basis = torch.stack([time**k for k in range(3)], 1)
        trend = basis @ torch.linalg.lstsq(basis, level[:, None]).solution[:, 0]
        swings.append(float((level - trend).std()))
    return max(swings, default=0.0)


def _repeats(mono: Tensor, note: int, start: float, sample_rate: int) -> float:
    """How well the wave matches itself one, two or four periods later (four covers two octaves down)."""
    size = 8192
    first = round((start + 0.02) * sample_rate)
    wave = mono[first : first + 2 * size]
    period = sample_rate / (440 * 2 ** ((note - 69) / 12))
    best = 0.0
    for periods in (1, 2, 4):
        lags = torch.arange(int(periods * period * 0.985), int(periods * period * 1.015) + 2)
        moved = wave.unfold(0, size, 1)[lags]
        score = moved @ wave[:size] / (moved.square().sum(1) * wave[:size].square().sum()).sqrt().clamp(min=1e-9)
        best = max(best, float(score.max()))
    return best


def _median(values: list[float]) -> float:
    return float(torch.tensor(values).median())
