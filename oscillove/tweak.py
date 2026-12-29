"""Adjusts a complete patch the way a player would, and fills in what makes it playable.

Every knob rests at a neutral setting that changes nothing. Straying from it has a price, so the search only
turns a knob when that brings the sound closer to the text.
"""

import math
import random

import torch
from torch import Tensor

from .preset import VitalPreset, connect, curve
from .synth import Param

KNOBS = (
    Param("brightness", -1, 1, 0, rest=0.3),
    Param("body", -1, 1, 0, rest=0.6),  # below about 150 Hz
    Param("attack", -1, 1, 0, rest=0.6),
    Param("length", -1, 1, 0, rest=0.5),
    Param("movement", 0, 1.4, 1, rest=0.6),  # scales the movement the patch already has
    Param("wobble", 0, 1, 0, rest=0.9),  # adds some
    Param("wobble_speed", -1.5, 3.2, 1, rest=0.9),  # log2 of Hz
    Param("width", -1, 1, 0, rest=0.7),
    Param("drive", -1, 1, 0, rest=0.75),
    Param("air", -1, 1, 0, rest=0.7),  # breath, bow and other noise
    Param("space", -1, 1, 0, rest=0.6),
)
# Logits it costs to turn each one all the way
PRICE = {
    "brightness": 1.5, "body": 1.5, "attack": 2.5, "length": 2, "movement": 1, "wobble": 5, "wobble_speed": 0,
    "width": 1.5, "drive": 4, "air": 3, "space": 2,
}  # fmt: skip
# What brings out a word that a patch turned out to lack
REMEDIES = {
    "dark": {"brightness": -0.7}, "bright": {"brightness": 0.7}, "warm": {"brightness": -0.4, "drive": -0.4},
    "harsh": {"brightness": 0.4, "drive": 0.7}, "pure": {"brightness": -0.4, "drive": -1.0, "width": -0.6},
    "noisy": {"air": 1.0}, "wobbly": {"wobble": 0.6}, "spacious": {"space": 0.8}, "bass": {"body": 0.7},
    "pad": {"attack": 0.4, "length": 0.6}, "pluck": {"attack": -0.8, "length": -0.8},
}  # fmt: skip
# Knobs that change what a sound is, not just its color. They stay put unless one of these words, or a feeling, asks
RESERVED = {"wobble": ("wobbly",), "wobble_speed": ("wobbly",), "attack": ("pad", "pluck"), "length": ("pad", "pluck")}
WAVE_KNOBS = ("wave_frame", "spectral_morph_type", "spectral_morph_amount", "distortion_type", "distortion_amount")
SOFTEST_STOP = 0.35  # 15 ms, as seconds ** 0.25. A sound cut off faster than that ends in a pop
ONE_SHOT = (2, 3)  # LFO modes that play once per note, like an envelope


def straying(knobs: Tensor, prices: dict[str, float] = PRICE, lean: dict[str, float] | None = None) -> Tensor:
    """(patches, KNOBS), 0-1 -> what it costs to be this far from neutral, or from where the text leans."""
    rest = torch.tensor([knob.position(knob.neutral + (lean or {}).get(knob.name, 0)) for knob in KNOBS])
    price = torch.tensor([float(prices[knob.name]) for knob in KNOBS])
    return (price * ((knobs - rest) / torch.maximum(rest, 1 - rest)).square()).sum(1)


def tweak(preset: VitalPreset, knobs: dict[str, float]) -> VitalPreset:
    settings = dict(preset.data["settings"])
    now = VitalPreset(preset.data | {"settings": settings})

    bright = knobs["brightness"]
    for i in _filters(now):
        settings[f"filter_{i}_cutoff"] = min(max(now[f"filter_{i}_cutoff"] + 26 * bright, 8), 136)
    if bright < 0:
        _low_pass(settings, now, 136 + 70 * bright)
    _shelf(settings, now, "high", 10 * max(bright, 0))
    _shelf(settings, now, "low", 9 * knobs["body"])

    attack, length = knobs["attack"], knobs["length"]
    settings["env_1_attack"] = now["env_1_attack"] * (1 + min(attack, 0)) + 0.8 * max(attack, 0)
    settings["env_1_decay"] = now["env_1_decay"] * 2 ** (0.7 * length)
    settings["env_1_release"] = now["env_1_release"] * 2 ** (0.4 * length)
    sustain = now["env_1_sustain"]
    settings["env_1_sustain"] = sustain * (1 + length) if length < 0 else sustain + (1 - sustain) * length
    for i in range(1, 9):
        if now[f"lfo_{i}_sync_type"] in ONE_SHOT and now[f"lfo_{i}_sync"] == 0:
            settings[f"lfo_{i}_frequency"] = now[f"lfo_{i}_frequency"] - 1.5 * length

    for number, source, _ in preset.modulations:
        if _moves(now, source):
            settings[f"modulation_{number}_amount"] = now[f"modulation_{number}_amount"] * knobs["movement"]
    if knobs["wobble"] > 0.02:
        lfo = _free_lfo(now)
        if lfo:
            _set_lfo(settings, lfo, knobs["wobble_speed"])
            for target, amount in _swing(settings, now).items():
                connect(settings, f"lfo_{lfo}", target, amount * knobs["wobble"])

    width = knobs["width"]
    for i in _oscillators(now):
        voices = now[f"osc_{i}_unison_voices"]
        if width < 0:
            settings[f"osc_{i}_stereo_spread"] = now[f"osc_{i}_stereo_spread"] * (1 + width)
            settings[f"osc_{i}_unison_detune"] = now[f"osc_{i}_unison_detune"] * (1 + 0.6 * width)
        elif width > 0.15:
            detune = now[f"osc_{i}_unison_detune"] if voices > 1 else 1.5
            settings[f"osc_{i}_unison_voices"] = min(max(voices, 2 + round(4 * width)), 16)
            settings[f"osc_{i}_unison_detune"] = detune + 1.5 * width

    drive = knobs["drive"]
    if drive < 0:
        settings["distortion_mix"] = now["distortion_mix"] * (1 + drive)
    elif drive > 0.02 and not now["distortion_on"]:
        settings |= {"distortion_on": 1.0, "distortion_type": 0.0, "distortion_drive": 18 * drive, "distortion_mix": 0.8}
    elif drive > 0.02:
        settings["distortion_drive"] = min(now["distortion_drive"] + 12 * drive, 30)

    air = knobs["air"]
    if now["sample_on"]:
        settings["sample_level"] = min(now["sample_level"] * 2 ** (air if air > 0 else 3 * air), 1)
    elif air > 0.05 and settings.get("sample", {}).get("name") == "White Noise":
        settings |= {"sample_on": 1.0, "sample_level": 0.3 * air, "sample_destination": 3.0}

    space = knobs["space"]
    reverb = now["reverb_dry_wet"] if now["reverb_on"] else 0.0
    if space < 0:
        settings["reverb_dry_wet"] = reverb * (1 + space)
        settings["delay_dry_wet"] = now["delay_dry_wet"] * (1 + space)
    elif space > 0.02:
        if not now["reverb_on"]:
            settings |= {"reverb_decay_time": 1.0, "reverb_pre_low_cutoff": 35.0, "reverb_size": 0.6}
        settings |= {"reverb_on": 1.0, "reverb_dry_wet": reverb + (0.55 - min(reverb, 0.55)) * space}
        settings["reverb_decay_time"] = float(settings.get("reverb_decay_time", 0.0)) + 1.2 * space
    return now


def cross(preset: VitalPreset, donor: VitalPreset, amount: float, rng: random.Random) -> VitalPreset:
    """Give a patch waves, and maybe a filter and movement, from another one. Its notes, envelopes and loudness stay."""
    settings = dict(preset.data["settings"])
    now = VitalPreset(preset.data | {"settings": settings})
    mine, theirs = _oscillators(now), _oscillators(donor)
    tables, lent = list(settings.get("wavetables", [])), donor.data["settings"].get("wavetables", [])
    if len(tables) == len(lent) == 3 and mine and theirs:
        for i in rng.sample(mine, max(1, round(amount * len(mine)))):
            other = rng.choice(theirs)
            tables[i - 1] = lent[other - 1]
            settings |= {f"osc_{i}_{knob}": donor[f"osc_{other}_{knob}"] for knob in WAVE_KNOBS}
        settings["wavetables"] = tables
    if rng.random() < amount and _filters(now) and _filters(donor):
        i, other = _filters(now)[0], _filters(donor)[0]
        settings |= {f"filter_{i}_{knob}": donor[f"filter_{other}_{knob}"] for knob in ("model", "style", "resonance", "drive")}
    lfo = _free_lfo(now)
    if lfo and mine and rng.random() < amount:
        _set_lfo(settings, lfo, rng.uniform(-3, 1))
        connect(settings, f"lfo_{lfo}", f"osc_{rng.choice(mine)}_wave_frame", rng.uniform(0.1, 0.5) * amount)
    return now


def complete(preset: VitalPreset) -> VitalPreset:
    """Fill free macros with useful controls, and give touch and the mod wheel something to do.

    None of it is heard until someone turns a macro or the wheel, except touch, which changes loudness.
    """
    data, settings = dict(preset.data), dict(preset.data["settings"])
    now = VitalPreset(data | {"settings": settings})
    sources = {source for _, source, _ in preset.modulations}
    settings["env_1_release"] = max(now["env_1_release"], SOFTEST_STOP)
    if "velocity" not in sources and not now["velocity_track"]:
        settings["velocity_track"] = 0.4
    if "mod_wheel" not in sources:
        _dormant_lfo(settings, now, "mod_wheel", {f"osc_{i}_tune": 0.15 for i in _oscillators(now)}, 2.4)

    jobs = [("TONE", _tone), ("MOVEMENT", _movement), ("SPACE", _space), ("DRIVE", _drive)]
    taken = " ".join(str(data.get(f"macro{i}", "")) for i in range(1, 5) if f"macro_control_{i}" in sources).upper()
    jobs = [(name, job) for name, job in jobs if not any(word in taken for word in ALIASES[name])]
    for i in range(1, 5):
        if jobs and f"macro_control_{i}" not in sources:
            name, job = jobs.pop(0)
            settings[f"macro_control_{i}"] = job(settings, now, f"macro_control_{i}")
            data[f"macro{i}"] = name
    return VitalPreset(data | {"settings": settings})


# What people already call these macros
ALIASES = {
    "TONE": ("TONE", "CUTOFF", "FILTER", "BRIGHT"),
    "MOVEMENT": ("MOVE", "LFO", "WOB", "MOTION"),
    "SPACE": ("SPACE", "REVERB", "VERB", "ROOM", "FX"),
    "DRIVE": ("DRIVE", "DIST", "GRIT", "DIRT"),
}


# Each returns where its macro rests


def _tone(settings: dict, now: VitalPreset, macro: str) -> float:
    for target in [f"filter_{i}_cutoff" for i in _filters(now)] or [_tone_control(settings, now)]:
        connect(settings, macro, target, 0.5, bipolar=True)
    return 0.5


def _movement(settings: dict, now: VitalPreset, macro: str) -> float:
    _dormant_lfo(settings, now, macro, {target: 0.7 * most for target, most in _swing(settings, now).items()}, 0.5)
    return 0.0


def _space(settings: dict, now: VitalPreset, macro: str) -> float:
    if not now["reverb_on"]:
        settings |= {
            "reverb_on": 1.0, "reverb_dry_wet": 0.0, "reverb_decay_time": 1.3, "reverb_size": 0.6,
            "reverb_pre_low_cutoff": 35.0,
        }  # fmt: skip
    connect(settings, macro, "reverb_dry_wet", 0.5)
    return 0.0


def _drive(settings: dict, now: VitalPreset, macro: str) -> float:
    if now["distortion_on"]:
        connect(settings, macro, "distortion_drive", 0.2)
    else:
        settings |= {"distortion_on": 1.0, "distortion_type": 0.0, "distortion_drive": 14.0, "distortion_mix": 0.0}
        connect(settings, macro, "distortion_mix", 1.0)
    return 0.0


def _dormant_lfo(settings: dict, now: VitalPreset, source: str, targets: dict[str, float], speed: float) -> None:
    """An LFO that does nothing until `source` brings it in."""
    lfo = _free_lfo(now)
    if not lfo:
        return
    _set_lfo(settings, lfo, speed)
    for target, most in targets.items():
        slot = connect(settings, f"lfo_{lfo}", target, 0.0)
        if slot:
            connect(settings, source, f"modulation_{slot}_amount", most / 2, bipolar=False)


def _swing(settings: dict, now: VitalPreset) -> dict[str, float]:
    """What an audible wobble moves, and how far: the tone, and the loudness with it."""
    return {_tone_control(settings, now): 0.35} | {f"osc_{i}_level": 0.45 for i in _oscillators(now)}


def _set_lfo(settings: dict, number: int, speed: float) -> None:
    lfos = list(settings["lfos"])
    lfos[number - 1] = curve([(0, 0), (0.5, 1), (1, 0)], "Sin", smooth=True)
    settings["lfos"] = lfos
    settings |= {f"lfo_{number}_frequency": speed, f"lfo_{number}_sync": 0.0, f"lfo_{number}_sync_type": 0.0}


def _free_lfo(now: VitalPreset) -> int | None:
    used = {source for _, source, _ in now.modulations}
    return next((i for i in range(8, 0, -1) if f"lfo_{i}" not in used), None)


def _moves(now: VitalPreset, source: str) -> bool:
    if source.startswith("random_"):
        return True
    return source.startswith("lfo_") and now[f"{source}_sync_type"] not in ONE_SHOT


def _oscillators(now: VitalPreset) -> list[int]:
    return [i for i in (1, 2, 3) if now[f"osc_{i}_on"]]


def _filters(now: VitalPreset) -> list[int]:
    """The ones in use that let lows through, so that opening them means brighter."""
    return [i for i in (1, 2) if now[f"filter_{i}_on"] and now[f"filter_{i}_blend"] < 1.5]


def _tone_control(settings: dict, now: VitalPreset) -> str:
    if _filters(now):
        return f"filter_{_filters(now)[0]}_cutoff"
    if not settings.get("filter_fx_on"):
        _low_pass(settings, now, 136)
    return "filter_fx_cutoff"


def _low_pass(settings: dict, now: VitalPreset, cutoff: float) -> None:
    """At the end of the chain, so it reaches sounds that skip the filters."""
    if now["filter_fx_on"]:
        settings["filter_fx_cutoff"] = min(now["filter_fx_cutoff"], cutoff)
    else:
        settings |= {
            "filter_fx_on": 1.0, "filter_fx_model": 0.0, "filter_fx_style": 0.0, "filter_fx_blend": 0.0,
            "filter_fx_resonance": 0.05, "filter_fx_cutoff": cutoff, "filter_fx_mix": 1.0,
        }  # fmt: skip


def _shelf(settings: dict, now: VitalPreset, side: str, gain: float) -> None:
    if abs(gain) < 0.1:
        return
    if not now["eq_on"]:
        settings |= {f"eq_{band}_gain": 0.0 for band in ("low", "band", "high")}
        settings |= {f"eq_{band}_mode": 0.0 for band in ("low", "band", "high")}
        settings |= {"eq_low_cutoff": 50.0, "eq_high_cutoff": 98.0, "eq_on": 1.0}
    settings[f"eq_{side}_gain"] = min(max(float(settings.get(f"eq_{side}_gain", 0.0)) + gain, -15), 15)
