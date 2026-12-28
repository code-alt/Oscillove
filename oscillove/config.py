from dataclasses import dataclass

from .words import CHARACTER, KIND


@dataclass(frozen=True)
class Config:
    # Audio front end
    sample_rate: int = 44_100
    clip_seconds: float = 3.0
    n_fft: int = 2048
    hop: int = 512
    n_mels: int = 96
    patch_frames: int = 8

    # Shared backbone
    width: int = 128
    depth: int = 2
    heads: int = 4
    embed_dim: int = 128
    max_text_bytes: int = 128

    # A patch can carry several labels at once ("plucky bass"), so each is scored on its own.
    character: tuple[str, ...] = tuple(CHARACTER)
    kind: tuple[str, ...] = tuple(KIND)

    @property
    def labels(self) -> tuple[str, ...]:
        return self.character + self.kind

    @property
    def clip_samples(self) -> int:
        return round(self.sample_rate * self.clip_seconds)
