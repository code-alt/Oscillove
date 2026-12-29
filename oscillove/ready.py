"""Finished presets for synths that Oscillove cannot listen to yet. It picks the closest one and changes nothing."""

import json
import shutil
from pathlib import Path

from .presets import Seed, _covered
from .prompt import read
from .words import tokens

FOLDER = Path(__file__).parent / "ready"
SYNTHS = {"serum": "Serum 2", "lovelysix": "LovelySix"}
INSTALLED = {"serum": "Documents/Xfer/Serum 2 Presets/Presets/User", "lovelysix": "Documents/LovelySix/Presets"}


def pick(synth: str, text: str, count: int = 1) -> list[Path]:
    """The presets whose names share the most with the text, best first."""
    words = tokens(read(text).text)
    files = sorted((FOLDER / synth).iterdir())
    names = {name for file in files for name in tokens(file.stem)}
    words += [name for name in names for word in tokens(text) if len(word) > 4 and name[:5] == word[:5]]  # growly, growling
    scores = {file: _covered(Seed(file.stem, (file.stem, *file.stem.split()), (0, 127)), words) for file in files}
    found = sorted((file for file in files if scores[file]), key=lambda file: -scores[file])
    if not found:
        raise ValueError(f"nothing for {SYNTHS[synth]} fits that. It has: {', '.join(file.stem.lower() for file in files)}")
    return found[:count]


def save(file: Path, folder: Path) -> Path:
    name = json.loads(file.read_text(encoding="utf-8"))["name"] if file.suffix == ".json" else file.stem
    folder.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy(file, folder / (name + file.suffix)))


def installed(synth: str) -> Path:
    folder = Path.home() / INSTALLED[synth]
    if not folder.parent.is_dir():
        raise FileNotFoundError(f"{SYNTHS[synth]}'s preset folder was not found. Open it once, or leave out --install.")
    return folder
