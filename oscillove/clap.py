"""The two listening models. They put text and sound in one space, so any description can be compared with any sound."""

import logging
import warnings
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config
from .synth import CLIP_SECONDS
from .words import spell_out

# Two models listen side by side: a sound that fools one rarely fools the other. The first is LAION's
# music model. The weights at laion/larger_clap_music are untrained by mistake (see
# huggingface.co/laion/larger_clap_music/discussions/2), so this uses a corrected conversion.
MODELS = {
    "openmirlab/larger_clap_music": "a6e30276b0e2f8a187f05255946c4f09bc144fc3",
    "laion/clap-htsat-unfused": "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
}
CONFIG = Config(sample_rate=48_000, clip_seconds=CLIP_SECONDS, embed_dim=512 * len(MODELS))
BATCH = 8
CACHE = Path.home() / ".cache" / "oscillove"
# dB below the loudest moment. CLAP reacts to noise far too quiet to hear, such as that of a 16-bit file,
# which is enough to change its mind about a dark sound. Cutting it off here makes that impossible.
HEARING_RANGE = 70
log = logging.getLogger(__name__)


class ClapBackbone(nn.Module):
    """Downloads about 1.4 GB on first use, then runs offline. The weights stay frozen.

    With the `gpu` extra installed, audio runs on any DirectX 12 graphics card, about 3x faster.
    """

    def __init__(self, models: dict[str, str | None] = MODELS, cache: str | Path = CACHE):
        super().__init__()
        self.ears = nn.ModuleList(_Clap(name, revision, Path(cache)) for name, revision in models.items())

    @torch.no_grad()
    def embed_audio(self, audio: Tensor) -> Tensor:
        """(clips, channels, samples) at 48 kHz, up to 10 seconds."""
        mono = audio.float().mean(1)
        mono = mono / mono.abs().amax(1, keepdim=True).clamp(min=1e-6)
        return self._join([ear.embed_audio(mono) for ear in self.ears])

    @torch.no_grad()
    def embed_text(self, texts: Sequence[str]) -> Tensor:
        texts = [spell_out(text).strip().lower() for text in texts]
        if not all(texts):
            raise ValueError("text is empty")
        # CLAP understands a sentence better than bare words. Use both.
        captions = [f"the sound of a {text}" for text in texts]
        return self._join([F.normalize(ear.embed_text(texts) + ear.embed_text(captions), dim=-1) for ear in self.ears])

    def _join(self, embeddings: list[Tensor]) -> Tensor:
        return torch.cat(embeddings, -1) / len(embeddings) ** 0.5


class _Clap(nn.Module):
    def __init__(self, name: str, revision: str | None, cache: Path):
        super().__init__()
        from transformers import AutoFeatureExtractor, AutoTokenizer, ClapModel
        from transformers.utils import logging as chatter

        chatter.disable_progress_bar()
        chatter.set_verbosity_error()

        self.model = ClapModel.from_pretrained(name, revision=revision).eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        extractor = AutoFeatureExtractor.from_pretrained(name, revision=revision)
        self.register_buffer("mel_bank", torch.tensor(extractor.mel_filters_slaney).float(), persistent=False)
        self.register_buffer("window", torch.hann_window(extractor.fft_window_size), persistent=False)
        self.hop, self.samples = extractor.hop_length, extractor.nb_max_samples
        self.gpu = self._open_gpu(cache / f"{name.replace('/', '--')}.onnx")

    def embed_audio(self, mono: Tensor) -> Tensor:
        parts = []
        for batch in mono.split(BATCH):
            mel = self._mel(batch)
            if self.gpu:
                # The GPU is fastest when every batch has the same shape, so fill up the last one.
                full = F.pad(mel, (0, 0, 0, 0, 0, 0, 0, BATCH - len(mel)))
                parts.append(torch.from_numpy(self.gpu.run(None, {"mel": full.numpy()})[0][: len(mel)]))
            else:
                parts.append(_AudioTower(self.model)(mel))
        return torch.cat(parts)

    def embed_text(self, texts: list[str]) -> Tensor:
        parts = []
        for start in range(0, len(texts), 64):
            tokens = self.tokenizer(texts[start : start + 64], padding=True, truncation=True, return_tensors="pt")
            parts.append(F.normalize(self.model.get_text_features(**tokens).pooler_output, dim=-1))
        return torch.cat(parts)

    def _mel(self, mono: Tensor) -> Tensor:
        """The input CLAP expects: the clip repeated to fill 10 seconds, as a log-mel picture."""
        if mono.shape[1] > self.samples:
            raise ValueError("CLAP hears at most 10 seconds at a time")
        repeated = mono.repeat(1, self.samples // mono.shape[1])
        filled = F.pad(repeated, (0, self.samples - repeated.shape[1]))
        spectrum = torch.stft(filled, len(self.window), self.hop, window=self.window, return_complex=True)
        power = spectrum.abs().square().transpose(1, 2) @ self.mel_bank
        level = (10 * power.clamp(min=1e-10).log10()).unsqueeze(1)
        return torch.maximum(level, level.amax((1, 2, 3), keepdim=True) - HEARING_RANGE)

    def _open_gpu(self, path: Path):
        try:
            import onnxruntime
        except ImportError:
            return None
        if "DmlExecutionProvider" not in onnxruntime.get_available_providers():
            return None
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        try:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".partial")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    # Newer opsets fall back to the CPU for some steps, which makes this slower.
                    torch.onnx.export(
                        _AudioTower(self.model).eval(), (torch.zeros(BATCH, 1, 1001, 64),), str(partial),
                        dynamo=False, opset_version=17, input_names=["mel"], output_names=["embedding"],
                    )
                partial.replace(path)
            return onnxruntime.InferenceSession(str(path), options, providers=["DmlExecutionProvider"])
        except Exception as problem:  # drivers vary, and the CPU always works
            log.warning("no GPU for CLAP, using the CPU: %s", problem)
            return None


class _AudioTower(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, mel: Tensor) -> Tensor:
        longer = torch.zeros(mel.shape[0], 1, dtype=torch.bool)
        pooled = self.model.audio_model(input_features=mel, is_longer=longer).pooler_output
        return F.normalize(self.model.audio_projection(pooled), dim=-1)
