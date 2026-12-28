"""The core: listen to a sound, read a description, say how well the timbre fits."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config
from .heads import LabelHead, MatchHead
from .prompt import read
from .words import find_words


@dataclass(frozen=True)
class Classification:
    name: str  # e.g. "dark synth bass"
    labels: dict[str, float]  # every label with its own probability
    calibrated: bool


@dataclass(frozen=True)
class CheckResult:
    match: float  # probability that the text describes this sound
    calibrated: bool  # False: do not show `match` as a confidence
    asked: dict[str, float]  # known labels found in the text, showing which part missed
    heard: Classification


class Checker(nn.Module):
    def __init__(self, cfg: Config, backbone: nn.Module):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone
        self.match = MatchHead(self.cfg.embed_dim)
        self.label = LabelHead(self.cfg.embed_dim, len(self.cfg.labels))

    @torch.inference_mode()
    def check(self, text: str, audio: Tensor, sample_rate: int) -> CheckResult:
        return self.check_all(text, [audio], sample_rate)[0]

    @torch.inference_mode()
    def check_all(self, text: str, clips: Sequence[Tensor], sample_rate: int) -> list[CheckResult]:
        """The same for several sounds at once, which takes hardly longer than one."""
        windows, text = [self._windows(clip, sample_rate) for clip in clips], read(text).text
        embedded = self.backbone.embed_audio(torch.cat(windows)).split([len(part) for part in windows])
        sounds = [F.normalize(part.mean(0, keepdim=True), dim=-1) for part in embedded]
        logits = self.match(self.backbone.embed_text([text]), torch.cat(sounds))[0]
        results = []
        for logit, sound in zip(logits, sounds, strict=True):
            heard = self._classify(sound)
            results.append(
                CheckResult(
                    match=self.match.calibrator(logit[None, None]).item(),
                    calibrated=bool(self.match.calibrator.fitted),
                    asked={word: heard.labels[word] for word in find_words(text) if word in heard.labels},
                    heard=heard,
                )
            )
        return results

    @torch.inference_mode()
    def classify(self, audio: Tensor, sample_rate: int) -> Classification:
        return self._classify(self.embed_sound(audio, sample_rate))

    def embed_sound(self, audio: Tensor, sample_rate: int) -> Tensor:
        """(channels, samples) of any length -> one embedding, averaged over clip-sized windows."""
        embedded = self.backbone.embed_audio(self._windows(audio, sample_rate))
        return F.normalize(embedded.mean(0, keepdim=True), dim=-1)

    def _classify(self, sound: Tensor) -> Classification:
        probs = self.label.calibrator(self.label(sound))[0].tolist()
        labels = dict(zip(self.cfg.labels, probs, strict=True))
        character = max(self.cfg.character, key=labels.__getitem__)
        kind = max(self.cfg.kind, key=labels.__getitem__)
        name = f"synth {kind}" if labels[character] < 0.5 else f"{character} synth {kind}"
        return Classification(name, labels, bool(self.label.calibrator.fitted))

    def _windows(self, audio: Tensor, sample_rate: int) -> Tensor:
        if audio.ndim != 2 or audio.numel() == 0:
            raise ValueError("audio must have shape (channels, samples) and not be empty")
        if not audio.isfinite().all():
            raise ValueError("audio contains NaN or infinite samples")
        if audio.abs().max() < 1e-5:
            raise ValueError("audio is silent")

        audio = resample(audio.float(), sample_rate, self.cfg.sample_rate)
        size = self.cfg.clip_samples
        chunks = list(audio.split(size, dim=-1))
        if len(chunks) > 1 and chunks[-1].shape[-1] < size // 2:
            chunks.pop()  # a short leftover would be mostly padding
        windows = torch.stack([F.pad(chunk, (0, size - chunk.shape[-1])) for chunk in chunks])
        level = windows.square().mean((1, 2))
        return windows[level > level.max() * 1e-6]  # skip gaps and tails 60 dB below the loudest

    @classmethod
    def load(cls, path: str | Path, backbone: nn.Module) -> "Checker":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        checker = cls(Config(**saved["config"]), backbone)
        missing, unexpected = checker.load_state_dict(saved["state"], strict=False)
        if unexpected or any(not name.startswith("backbone.") for name in missing):
            raise ValueError(f"{path} belongs to a different version")
        return checker.eval()


def resample(audio: Tensor, source: int, target: int) -> Tensor:
    """Band-limited resampling of a whole clip through its spectrum."""
    if source == target:
        return audio
    samples = max(1, round(audio.shape[-1] * target / source))
    return torch.fft.irfft(torch.fft.rfft(audio), n=samples) * (samples / audio.shape[-1])
