"""Vital's preset format."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

MODULATIONS = 64

Points = Sequence[tuple[float, float]]


class VitalPreset:
    """Wraps the preset JSON. Whatever is not changed on purpose is kept as it was."""

    def __init__(self, data: dict[str, Any]):
        if not isinstance(data.get("settings"), dict) or "synth_version" not in data:
            raise ValueError("not a Vital preset: needs 'settings' and 'synth_version'")
        self.data = data

    @classmethod
    def load(cls, path: str | Path) -> "VitalPreset":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(self.dump())

    def dump(self) -> bytes:
        return json.dumps(self.data, allow_nan=False).encode()

    def __getitem__(self, name: str) -> float:
        return float(self.data["settings"].get(name, default(name)))

    def change(self, values: dict[str, float]) -> "VitalPreset":
        settings = self.data["settings"] | {name: float(value) for name, value in values.items()}
        return VitalPreset(self.data | {"settings": settings})

    @property
    def modulations(self) -> list[tuple[int, str, str]]:
        """(number, source, destination) of every connection in use."""
        slots = enumerate(self.data["settings"].get("modulations", []), 1)
        return [(i, m["source"], m["destination"]) for i, m in slots if m.get("source") and m.get("destination")]


# Vital fills in whatever a preset leaves out. These are the defaults we rely on when reading one.
DEFAULTS = {
    "cutoff": 60, "resonance": 0.5, "attack": 0.1495, "decay": 1, "sustain": 1, "release": 0.5476,
    "unison_voices": 1, "unison_detune": 4.472, "level": 0.7071, "osc_1_on": 1, "volume": 5473.04,
    "reverb_dry_wet": 0.25, "chorus_dry_wet": 0.5, "delay_dry_wet": 0.3334, "distortion_mix": 1, "mix": 1,
    "frequency": 1, "sync": 1, "stereo_spread": 1,
}


def default(name: str) -> float:
    return DEFAULTS.get(name, DEFAULTS.get(name.split("_", 2)[-1], 0.0))


def connect(
    settings: dict[str, Any], source: str, target: str, amount: float,
    bipolar: bool | None = None, shape: Points | None = None,
) -> int | None:
    """Add a modulation in the first free slot. Returns its number, or None when all are taken."""
    slots = [dict(slot) for slot in settings.get("modulations", [])]
    slots += [{"source": "", "destination": ""} for _ in range(MODULATIONS - len(slots))]
    free = next((i for i, slot in enumerate(slots) if not slot.get("source") and not slot.get("destination")), None)
    if free is None:
        return None
    slots[free] = {"source": source, "destination": target}
    if shape:
        slots[free]["line_mapping"] = curve(shape, "Curve")
    settings["modulations"] = slots
    both_ways = source.startswith(("lfo", "random", "stereo", "pitch")) if bipolar is None else bipolar
    prefix = f"modulation_{free + 1}_"
    settings |= {f"{prefix}amount": float(amount), f"{prefix}bipolar": float(both_ways)}
    settings |= {f"{prefix}power": 0.0, f"{prefix}stereo": 0.0, f"{prefix}bypass": 0.0}
    return free + 1


def curve(points: Points, name: str, smooth: bool = False) -> dict[str, Any]:
    """Points of (0-1, 0-1), higher is more. Vital itself counts height downwards."""
    flat = [float(x) for px, py in points for x in (px, 1 - py)]
    return {"num_points": len(points), "points": flat, "powers": [0.0] * len(points), "name": name, "smooth": smooth}
