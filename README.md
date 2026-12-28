# Oscillove

Describe a sound, get a preset for the [Vital](https://vital.audio) synth.

```
oscillove "dark pad, slow attack, no reverb"
```

It finds the closest patch it knows, plays it on your own copy of Vital, and repairs what is wrong: a pop, bad tuning, or a word
it missed. You get a `.vital` preset to open and edit, and a `.wav` to hear it.

## Install

You need Python 3.11 or newer and Vital, with its VST3 plugin. The free version is enough.

```
git clone https://github.com/code-alt/Oscillove
cd Oscillove
pip install .
```

On Windows with a DirectX 12 graphics card, `pip install ".[gpu]"` listens faster. The first run downloads 1.4 GB of
listening models. After that it works offline.

## Use

| Command | What it does |
| --- | --- |
| `oscillove` | Stays open: type a sound, Enter for another version, `r` to refine it, `p` to play it, `q` to quit |
| `oscillove "acid bass" --takes 3` | Three versions |
| `oscillove "acid bass" --play` | Plays it when done |
| `oscillove "acid bass" --install` | Also puts it in Vital's preset browser, under User |
| `oscillove "acid bass" --out sounds` | Saves there instead of in `patches` |
| `oscillove "acid bass, bright" --refine` | Keeps adjusting it by ear, to follow the words more closely |
| `oscillove "acid bass, bright" --rounds 10` | Refines for longer |
| `oscillove check "dark pad" sound.wav` | Says how well any sound fits a description |

A patch takes a few seconds, after about 20 to load everything. Staying open is quicker for several, because that happens once.
Refining takes about a minute.

**Be direct.** Name the sound, then describe it: `warm electric piano, soft`, `punchy fm bass`, `metallic bell, long`. Casual words
such as "crunchy" or "lofi" are fine. It matches words rather than understanding sentences, so leave out stories, comparisons,
and song or artist names.

## Good to know

- Synth sounds are its strength. Realistic acoustic instruments are a bonus.
- The match percentage says how well the sound fits the words, not how good it is. Use your ears.
- Every patch has four working macros, and responds to touch and the mod wheel.
- If Vital is somewhere unusual, set `VITAL_PLUGIN` to the path of `Vital.vst3`.
- If memory is short, refining plays fewer candidates at once and gets slower. Closing big programs helps.
- Tested on Windows with Vital 1.0.7. macOS and Linux are untested.

## Weights

They are in `oscillove/weights`: `checker.pt` judges sounds, `library.pt` holds how thousands of patches sound, and `presets.zip`
holds the patches everything starts from.

## License and credit

Code and weights: [GPL-3.0](LICENSE). The patches you make are yours, for any use.

It listens with [CLAP](https://huggingface.co/laion/clap-htsat-unfused) and its
[music version](https://huggingface.co/openmirlab/larger_clap_music) (Apache-2.0, downloaded separately), and plays Vital
through [pedalboard](https://github.com/spotify/pedalboard) (GPL-3.0). Not affiliated with Vital.
