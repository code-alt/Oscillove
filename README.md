# Oscillove

Describe a sound, get a preset for [Vital](https://vital.audio). It also has finished presets for
[Serum 2](https://xferrecords.com/products/serum-2) and [LovelySix](https://github.com/code-alt/LovelySix).

```
oscillove "dark pad, slow attack, no reverb"
```

It finds the closest patch it knows, plays it on your own copy of Vital, and repairs what is wrong: a pop, bad tuning, or a word
it missed. You get a `.vital` preset to open and edit, and a `.wav` to hear it.

## Install

You need Python 3.11 or newer. To make Vital patches you also need Vital, with its VST3 plugin. The free version is enough.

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
| `oscillove "acid bass" --install` | Also puts it in the synth's preset browser |
| `oscillove "acid bass" --out sounds` | Saves there instead of in `patches` |
| `oscillove "acid bass, bright" --refine` | Keeps adjusting it by ear, to follow the words more closely |
| `oscillove "acid bass, bright" --rounds 10` | Refines for longer |
| `oscillove "acid bass" --unique 60` | Mixes in parts of other patches, so it sounds less like the one it started as |
| `oscillove "supersaw lead" --synth serum` | Picks the closest finished preset for Serum 2, or for `lovelysix` |
| `oscillove check "dark pad" sound.wav` | Says how well any sound fits a description |

A patch takes a few seconds, after about 20 to load everything. Staying open is quicker for several, because that happens once.
Refining takes about a minute.

**Be direct.** Name the sound, then describe it: `warm electric piano, soft`, `punchy fm bass`, `metallic bell, long`. Casual words
such as "crunchy" or "lofi" are fine. It matches words rather than understanding sentences, so leave out stories, comparisons,
and song or artist names.

## Serum 2 and LovelySix

There are 10 presets for Serum 2 and 12 for LovelySix: mostly basses and leads, plus plucks, two Serum pads and an organ.
Oscillove picks the one whose name fits best and does not change it. Scoring, repairs and `--refine` are for Vital only,
because Oscillove has to hear a patch to judge it. The files are in `oscillove/ready`.

## Good to know

- Synth sounds are its strength. Realistic acoustic instruments are a bonus.
- The match percentage says how well the sound fits the words, not how good it is. Use your ears.
- Every Vital patch has four working macros, and responds to touch and the mod wheel.
- `--unique` goes from 0 to 100, where 100 is as different as two unrelated patches. It can miss your
  number, often on the low side, because fitting the words comes first. It takes 10 to 40 seconds longer.
- If Vital is somewhere unusual, set `VITAL_PLUGIN` to the path of `Vital.vst3`.
- If memory is short, refining plays fewer candidates at once and gets slower. Closing big programs helps.
- Tested on Windows with Vital 1.0.7. macOS and Linux are untested.

## Where this is going

The goal is to describe a sound and get a patch worth keeping on whatever synth you own, as something you can open, learn from
and change. A preset does that in a way a finished audio clip can't.

Today that works best on Vital, where Oscillove writes a patch, plays it, hears what is wrong and fixes it. Serum 2 and LovelySix
have finished presets so far, and making new ones from text is the next step for them.

It doesn't have to stop at plugins. In a separate experiment, not included here, the same prompt reader helped make patches for
an Arturia PolyBrute, a real analog synth, and we got some great ones. A favorite came from "warm dark pad into acid bass": a pad
on one side of the morph knob, a bass on the other, and nearly two instruments in one.

Still to solve:

- **New patches for more synths.** Each one has its own controls and its own idea of what a knob does.
- **Surprise.** `--unique` is a start, but a patch should be able to be unusual and still be what you asked for.
- **Taste.** It can hear whether a sound is dark or out of tune. It can't hear whether it is good, so that part is still yours.

## Weights

They are in `oscillove/weights`: `checker.pt` judges sounds, `library.pt` holds how thousands of patches sound, and `presets.zip`
holds the patches everything starts from.

## License and credit

Code and weights: [GPL-3.0](LICENSE). The patches you make are yours, for any use.

It listens with [CLAP](https://huggingface.co/laion/clap-htsat-unfused) and its
[music version](https://huggingface.co/openmirlab/larger_clap_music) (Apache-2.0, downloaded separately), and plays Vital
through [pedalboard](https://github.com/spotify/pedalboard) (GPL-3.0). Not affiliated with Vital or Xfer Records.
