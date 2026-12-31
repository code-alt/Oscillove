"""Reads a prompt the way a person means it: "gimme something creepy, not too bright" names no sound at all.

Three tables hold the vocabulary. **Add your own words here.**
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache, lru_cache

from .presets import index
from .words import SAYINGS, find_words, spell_out, stands_in, tokens

# Other names for a sound, and what the patches call it
NAMES = {
    "rnb keys, r&b keys, soul keys, soulful keys, smooth keys": "neo soul keys",
    "vaporwave keys, city pop keys, ballad keys, 80s keys": "80s electric piano",
    "keys, keyboard": "electric piano keys",
    "saloon piano, honky tonk piano, felt piano": "upright piano",
    "clav, clavi": "clavinet",
    "videogame, 8bit, 16 bit, chip tune, arcade, console game": "video game",
    "brostep bass, tearout bass, dub step bass": "dubstep bass",
    "shimmery pad, sparkly pad, sparkling pad, shimmering pad": "shimmer pad",
    "wub wub, wubs, wubby": "wub",
    "boom bap bass": "fat bass",
    "liquid bass, neurofunk bass, drum n bass, d&b bass, drum & bass": "dnb bass",
    "synthwave bass, outrun bass, 80s bass, boogie bass": "analog bass",
    "synthwave lead, outrun lead": "analog lead",
    "low end, subby": "sub bass",
    "super saw, saw stack, rave saws": "supersaw",
    "voices, vocals, singers, singing, vocal": "choir",
    "vocal pad, voice pad, angel pad": "choir pad",
    "talking bass, yoi bass": "growl bass",
    "sweep up, sweeping noise, noise riser, buildup, build-up": "white noise sweep",
    "pew, pew pew, ray gun, raygun": "laser",
    "movie strings, film strings, orchestral strings, cinematic strings": "string orchestra",
    "robot noise, robot noises": "robot voice",
    "whistle lead, whistling synth": "whistling lead",
    "steel pan, steelpan, steel pans": "steel drum",
    "bass drum": "kick drum",
    "double bass, stand up bass, standup bass": "upright bass",
    "fiddle": "violin",
    "horns, horn section": "brass section",
    "mallets": "marimba",
    "under water, under the sea": "underwater",
}

# How a sound feels: the plain word for it, or "" to keep it as it is, and which knobs of `tweak.py` it leans on (-1 to 1)
FEELS: dict[str, tuple[str, dict[str, float]]] = {
    "dreamy, floaty, floating, hazy, dreamlike, blissful": ("ethereal", {"space": 0.4, "width": 0.2, "brightness": -0.1}),
    "lofi, lo-fi, lo fi, dusty, worn, cassette, old school, oldschool": ("", {"brightness": -0.4, "wobble": 0.1, "air": 0.2, "drive": 0.15}),
    "vintage, retro": ("", {"brightness": -0.15, "drive": 0.1}),
    "crunchy, gritty, grit, grimy, dirty, filthy, nasty, fuzzy, overdriven, distorted, distortion, crushed": ("distorted", {"drive": 0.9}),
    "soft, gentle, smooth, silky, tender, delicate": ("soft", {"brightness": -0.25, "drive": -0.5}),
    "mellow, chill, relaxed, relaxing, cozy, laid back": ("mellow", {"brightness": -0.3, "drive": -0.4}),
    "punchy, punches, punch, hits hard, hard hitting, snappy, tight, bouncy, slaps, knocks": ("punchy", {"attack": -0.8, "length": -0.25}),
    "fat, phat, thick, chunky, beefy": ("fat", {"body": 0.4, "width": 0.2}),
    "big, huge, massive, giant, enormous": ("", {"body": 0.3, "width": 0.3, "space": 0.1}),
    "wide, stereo, panoramic": ("wide", {"width": 0.6}),
    "narrow, mono": ("", {"width": -0.9}),
    "detuned, out of tune, wonky": ("detuned", {"width": 0.5}),
    "thin, small, tiny": ("thin", {"body": -0.6, "width": -0.3}),
    "short, staccato": ("short", {"length": -0.6}),
    "long, sustained, endless": ("long", {"length": 0.5}),
    "swelling, slow attack, slowly opens up, opens up, fades in, fade in, slowly builds": ("swelling", {"attack": 0.5}),
    "dry, upfront": ("dry", {"space": -0.9}),
    "reverb, echo, echoey, delay": ("", {"space": 0.6}),
    "spacious, washed out, roomy, wet, cathedral": ("spacious", {"space": 0.6, "width": 0.3}),
    "breathy, whispery": ("airy", {"air": 0.5}),
    "clean, polished": ("clean", {"drive": -0.8, "air": -0.3}),
    "static, steady": ("steady", {"movement": -0.8}),
    "evolving, alive, shifting, morphing": ("evolving", {"movement": 0.3}),
    "dull, muted, muffled, underwater, under water, under the sea, submerged": ("muffled", {"brightness": -0.6}),
    "crisp, sparkly, sparkle, shimmery, icy, cold, frozen, shiny, glittery": ("bright", {"brightness": 0.35}),
    "deep, boomy, rumbling": ("deep", {"body": 0.5}),
    "wobble, wobbly, wobbling, wobbles": ("wobbly", {"wobble": 0.4}),
    "vibrato, tremolo": ("", {"wobble": 0.35, "wobble_speed": 1.3}),
    "sad, melancholy, melancholic, moody, lonely, emotional, nostalgic, somber": ("melancholic", {"brightness": -0.2, "space": 0.2}),
    "happy, cheerful, uplifting, joyful": ("bright", {"brightness": 0.2}),
    "angry, evil, brutal, vicious, mean": ("aggressive", {"drive": 0.7, "attack": -0.4}),
}
# What to do when one of the words in `words.py` is ruled out. Every other feeling is simply turned the other way
DENIED = {"bright": {"brightness": -0.4}, "dark": {"brightness": 0.35}, "harsh": {"brightness": -0.25, "drive": -0.5},
          "noisy": {"air": -0.8}, "wobbly": {"wobble": -1.0, "movement": -0.6}, "spacious": {"space": -0.9}}  # fmt: skip

# Where to start when a prompt sets a scene and names no sound. The first that fits wins
SCENES = {
    "creepy, spooky, scary, horror, haunted, eerie, sinister, ominous, abandoned, nightmare": "dark pad",
    "underwater, under water, under the sea, ocean, submerged": "dark pad",
    "angel, angelic, angels, heaven, heavenly": "angelic pad",
    "dreamy, floaty, floating, ethereal, hazy, blissful, dreamlike, magical, fairy": "ethereal pad",
    "lullaby, nursery, baby, christmas": "music box",
    "church, cathedral, hymn": "church organ",
    "spaceship, rocket, taking off, launch": "riser",
    "alien, ufo, sci-fi, scifi, transmission": "theremin",
    "glitchy, glitch": "robot voice",
    "epic, cinematic, trailer, movie, film, soundtrack": "cinematic pad",
    "rave": "rave stab",
    "game, jump, coin": "video game",
    "80s, synthwave, outrun, retrowave": "80s pad",
    "jazz, jazzy, lounge": "electric piano",
    "arp, arpeggio, sequence, melody, plucky": "synth pluck",
    "festival, edm, anthem": "supersaw",
    "sad, moody, warm, rainy, cozy, chill, relaxing, sleep, meditation, study, ambient, peaceful, calm": "warm pad",
}

FILLER = set(
    "a about all also an and are at be but by can classic could do drop for from get gimme give gonna got has have help hey hi i id idea "
    "if im in into is its it just keep kind kinda let lets like little lot make maybe me my need nice of oh ok okay on or patch "
    "perfect please pls preset really should so some something somewhat song sort sound sounding sounds super take than thanks that thats "
    "the them then there these thing think this those though to track tune use used uses using very vibe vibes want wants was what "
    "when where which while with would yeah yo you your youre".split()
)
STRENGTH = {"really": 1.4, "very": 1.4, "super": 1.4, "so": 1.3, "extremely": 1.7, "insanely": 1.7, "more": 1.2,
            "slightly": 0.5, "bit": 0.5, "little": 0.5, "kinda": 0.6, "somewhat": 0.6, "touch": 0.5, "subtle": 0.5}  # fmt: skip
# "Not too bright pad" rules out one word. "Without any reverb" rules out all that follows, up to the next turn of phrase
NOT_THIS = {"not", "isnt", "less", "dont", "doesnt", "arent", "never", "wont"}
NONE_OF = {"no", "without", "minus", "except", "zero"}
PASSED_OVER = {"a", "an", "any", "the", "too", "so", "that", "very", "really", "much", "be", "sound", "make", "it", "want", "super", "overly", "as"}
TOO = {"too", "so", "that", "very", "really", "super", "overly", "as"}
JOINED = {"or", "and", "nor"}
TURNS = {",", "but", "just", "keep", "with", "please", "though", "still", "for", "instead", "in", "on", "like"}


# Words of their own that are one letter away from one of ours
LOOKALIKES = set(
    "attach ballard braking breaching breath breathe closer closes closet concept concern convert copper doubled fairly framed garbage "
    "harmonic housed hunted lovely mediation medication mental morphine policy polite powder racket ranging recorded related relating "
    "relayed robber rocked rubbed sample scatter selling signing simpler simply sinking sleeping spaced sparing spelling sprang sprint "
    "spying squared staring storing strand stream streaming strong sturdy superb supper swinging taxing tended tinder trailed waiter "
    "walter wasted wished trial".split()
)


@dataclass(frozen=True)
class Reading:
    text: str  # in words that the models and the patches know
    avoid: tuple[str, ...] = ()  # words of `words.py` that were ruled out
    lean: dict[str, float] = field(default_factory=dict)  # knob -> how far from neutral, -1 to 1


@lru_cache(1024)
def read(text: str) -> Reading:
    words = re.findall(r"[a-z0-9&-]+|[,.;:!?]", re.sub(r"['\u2019]", "", spell_out(text).lower()))
    kept, denied = _split(["," if word in ".;:!?" else _corrected(word) for word in words])
    said, ruled_out = f" {' '.join(kept)} ", ""
    plain, lean, felt = said, [], []
    for alias, sound in _aliases(NAMES):
        plain = plain.replace(f" {alias} ", f" {sound} ")
    for alias, (word, knobs) in _aliases(FEELS):
        if f" {alias} " in plain:
            before = plain.split(f" {alias} ")[0].split()[-2:]
            strength = next((STRENGTH[word] for word in reversed(before) if word in STRENGTH), 1.0)
            if knobs not in felt:  # "crunchy distorted" is one feeling, said twice
                lean.append({knob: strength * amount for knob, amount in knobs.items()})
                felt.append(knobs)
            if word and not names_a_sound(alias):
                plain = plain.replace(f" {alias} ", f" {word} ")
    for phrase, strength in denied:
        phrase = f" {phrase} "
        for alias, (word, knobs) in _aliases(FEELS):
            if f" {alias} " in phrase:
                phrase = phrase.replace(f" {alias} ", f" {word or alias} ")
                if word not in DENIED:
                    lean.append({knob: -strength * amount for knob, amount in knobs.items()})
        lean += [{knob: strength * amount for knob, amount in DENIED[word].items()} for word in find_words(phrase) if word in DENIED]
        ruled_out += f"{phrase}, "
    avoid = tuple(find_words(ruled_out))

    core = [word for word in plain.replace(",", " ").split() if word not in FILLER and word not in STRENGTH]
    if not names_a_sound(" ".join(core)):
        core += next((sound for alias, sound in _aliases(SCENES, longest=False) if f" {alias} " in said), "").split()
    total = {knob: sum(row.get(knob, 0.0) for row in lean) for row in lean for knob in row}
    return Reading(
        " ".join(dict.fromkeys(core)) or ("synth" if denied else text),  # each word once: saying it twice does not make it more so
        avoid,
        {knob: max(-1.0, min(1.0, amount)) for knob, amount in total.items()},
    )


def names_a_sound(text: str) -> bool:
    words = tokens(text)
    return any(stands_in(name, words) for name in _names())


def _split(words: list[str]) -> tuple[list[str], list[tuple[str, float]]]:
    """What is asked for, and the phrases that are ruled out, each with how firmly."""
    kept, denied, i = [], [], 0
    while i < len(words):
        word = words[i]
        i += 1
        if word not in NOT_THIS | NONE_OF:
            kept.append(word)
            continue
        whole = word in NONE_OF or words[i : i + 1] in (["a"], ["an"])
        strength = 1.7 if word in NONE_OF else 1.0
        while i < len(words) and words[i] in PASSED_OVER:
            strength = 0.5 if words[i] in TOO or word == "less" else strength  # "not too bright" is not "dark"
            i += 1
        phrase: list[str] = []
        while i < len(words) and words[i] not in TURNS | NOT_THIS | NONE_OF:
            if phrase and not whole and words[i] not in JOINED and phrase[-1] not in JOINED:
                break
            phrase.append(words[i])
            i += 1
        if word in NOT_THIS and whole and len(phrase) > 1 and names_a_sound(phrase[-1]):
            kept.append(phrase.pop())  # "not a harsh lead" still asks for a lead
        denied.append((" ".join(phrase), strength))
    return kept, denied


def _aliases(table: dict, longest: bool = True) -> Iterable[tuple]:
    pairs = [(alias.strip(), value) for aliases, value in table.items() for alias in aliases.split(",")]
    return sorted(pairs, key=lambda pair: -len(pair[0].split())) if longest else pairs


@cache
def _names() -> tuple[tuple[str, ...], ...]:
    """Every way to ask for one of the sounds we have."""
    return tuple(tuple(tokens(name)) for name in index()["names"])


@cache
def _vocabulary() -> frozenset[str]:
    phrases = [alias for table in (NAMES, FEELS, SCENES) for alias, _ in _aliases(table)]
    phrases += [saying for sayings in SAYINGS.values() for saying in sayings]
    return frozenset(word for phrase in phrases for word in tokens(phrase)) | {word for name in _names() for word in name}


@cache
def _corrected(word: str) -> str:
    """Undoes one missing, extra, wrong or swapped letter if that leaves no doubt. In a short word, only a swap."""
    if len(word) < 5 or word in LOOKALIKES | FILLER | STRENGTH.keys() or not word.isalpha() or _vocabulary() & {word, *tokens(word)}:
        return word
    near = [known for known in _vocabulary() if len(known) >= 5 and known[0] == word[0] and _one_slip(word, known)]
    if len(word) == 5:
        near = [known for known in _vocabulary() if known[0] == word[0] and sorted(known) == sorted(word)]
    return near[0] if len(near) == 1 else word


def _one_slip(a: str, b: str) -> bool:
    a, b = sorted((a, b), key=len)
    i = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), len(a))
    if len(a) < len(b):
        return a[i:] == b[i + 1 :]
    return len(a) == len(b) and (a[i + 1 :] == b[i + 1 :] or (a[i : i + 2] == b[i : i + 2][::-1] and a[i + 2 :] == b[i + 2 :]))
