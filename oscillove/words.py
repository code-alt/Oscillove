"""Words with a fixed meaning, each defined by what can be measured in the sound.
"""

import re
from collections.abc import Sequence

import torch
from torch import Tensor

from .acoustics import MEASURES

INF = float("inf")
# word -> {measure: (surely not below, yes from, yes to, surely not above)}. A word applies when every
# measure is in its yes range, and does not when any is in a "surely not" range. In between is left open.
CHARACTER = {
    "dark": {"centroid": (0, 0, 700, 1500)},
    "bright": {"centroid": (1800, 3200, INF, INF)},
    "warm": {"centroid": (200, 350, 1300, 2300), "high": (0, 0, 0.01, 0.06), "harmonic": (0.7, 0.9, 1, 1),
             "purity": (0, 0, 0.85, 0.98)},
    "harsh": {"high": (0.05, 0.25, 1, 1)},
    "pure": {"purity": (0.75, 0.93, 1, 1), "harmonic": (0.9, 0.97, 1, 1)},
    "metallic": {"harmonic": (0, 0, 0.88, 0.97), "noise": (0, 0, 0.03, 0.15), "low": (0, 0, 0.3, 0.6),
                 "centroid": (400, 900, INF, INF)},
    "noisy": {"noise": (0.01, 0.1, 1, 1)},
    "wobbly": {"wobble": (1.5, 3.2, INF, INF), "held": (-20, -12, 0, 0), "attack": (0, 0, 0.2, 0.5)},
    "spacious": {"tail": (-40, -22, 0, 0)},
}
KIND = {
    "bass": {"low": (0.15, 0.6, 1, 1), "attack": (0, 0, 0.1, 0.4), "noise": (0, 0, 0.05, 0.2)},
    "lead": {"attack": (0, 0, 0.05, 0.2), "held": (-12, -5, 0, 0), "low": (0, 0, 0.2, 0.6),
             "noise": (0, 0, 0.03, 0.15), "harmonic": (0.5, 0.75, 1, 1), "centroid": (300, 800, INF, INF)},
    "pad": {"attack": (0.04, 0.15, INF, INF), "held": (-20, -6, 0, 0)},
    "pluck": {"attack": (0, 0, 0.03, 0.1), "held": (-INF, -INF, -25, -10)},
    "keys": {"attack": (0, 0, 0.03, 0.1), "held": (-35, -22, -8, -4), "harmonic": (0.8, 0.92, 1, 1),
             "noise": (0, 0, 0.02, 0.1)},
    "bell": {"attack": (0, 0, 0.03, 0.1), "held": (-60, -40, -6, -3), "harmonic": (0, 0, 0.92, 0.985),
             "low": (0, 0, 0.1, 0.4), "noise": (0, 0, 0.03, 0.15)},
}
WORDS = CHARACTER | KIND

# Other ways to say each word. The listening models already understand many more than these.
SAYINGS = {
    "dark": ("dark", "muffled", "murky", "gloomy"),
    "bright": ("bright", "brilliant", "shiny", "sparkling"),
    "warm": ("warm", "mellow", "round", "cozy"),
    "harsh": ("harsh", "aggressive", "piercing", "abrasive"),
    "pure": ("pure", "plain", "sine-like", "simple"),
    "metallic": ("metallic", "clangy", "inharmonic", "tinny"),
    "noisy": ("noisy", "breathy", "hissing", "airy"),
    "wobbly": ("wobbly", "wobbling", "pulsing", "undulating"),
    "spacious": ("spacious", "reverberant", "ambient", "ethereal"),
    "bass": ("bass", "bassline", "low bass", "sub bass"),
    "lead": ("lead", "lead line", "solo lead", "melody lead"),
    "pad": ("pad", "swell", "slow pad", "atmosphere"),
    "pluck": ("pluck", "stab", "short pluck", "plucked string"),
    "keys": ("keys", "electric piano", "keyboard", "piano"),
    "bell": ("bell", "chime", "bells", "glockenspiel"),
}


def judge(measures: Tensor) -> Tensor:
    """(clips, MEASURES) -> (clips, WORDS): 1 applies, 0 does not, 0.5 is open."""
    columns = []
    for rules in WORDS.values():
        yes = torch.ones(len(measures), dtype=torch.bool)
        no = ~yes
        for name, (never_below, low, high, never_above) in rules.items():
            value = measures[:, MEASURES.index(name)]
            yes &= (value >= low) & (value <= high)
            no |= (value < never_below) | (value > never_above)
        columns.append(torch.where(yes, 1.0, torch.where(no, 0.0, 0.5)))
    return torch.stack(columns, 1)


def spell_out(text: str) -> str:
    """One spelling for the many people use: "epiano", "e piano" and "EPs" are all electric pianos."""
    return re.sub(r"\b(e[ -]?pianos?|eps?|elec\.? pianos?)\b", "electric piano", text, flags=re.IGNORECASE)


DECADE = re.compile(r"\d0s")


def tokens(text: str) -> list[str]:
    """Lower case, and singular so that "bells" finds "bell"."""
    words = re.findall(r"\d0s|[a-z]+|\d+", spell_out(text).lower())
    return [word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word for word in words]


def stands_in(name: Sequence[str], words: Sequence[str]) -> bool:
    """The words of a name must stand together, but a decade may be anywhere: "a brass sound from the 80s"."""
    decades = {word for word in name if DECADE.fullmatch(word)}
    rest = " ".join(word for word in name if word not in decades)
    return decades <= set(words) and f" {rest} " in f" {' '.join(words)} "


def find_words(text: str) -> list[str]:
    """The words above that a text asks for, also when it uses another saying."""
    text = f" {' '.join(re.findall(r'[a-z-]+', spell_out(text).lower()))} "
    return [
        word for word, sayings in SAYINGS.items()
        if any(f" {saying} " in text or f" {saying}s " in text for saying in sayings)
    ]
