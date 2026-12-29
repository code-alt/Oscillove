"""The command line: oscillove "dark pad, slow attack"."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TAKES = 8  # after this many, takes start to repeat
WORKERS = 2  # copies of Vital for an instant patch. Opening more takes longer than it saves

HELP = """examples:
  oscillove "dark pad, slow attack, no reverb"    one patch
  oscillove "acid bass" --takes 3 --play          three versions, played when done
  oscillove "acid bass, bright" --refine          take a minute to follow the words more closely
  oscillove "warm keys" --install                 also show it in Vital's preset browser
  oscillove                                       stay open and try things
  oscillove "supersaw lead" --synth serum         the closest finished Serum 2 preset
  oscillove check "dark pad" sound.wav            how well does a sound fit a description?

Be direct: name the sound, then describe it. It matches words rather than understanding
sentences, so leave out stories, comparisons, and song or artist names.
"""


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")  # it advises everyone to log in, which nobody needs here
    try:
        if sys.argv[1:2] == ["check"]:
            _check(sys.argv[2:])
        else:
            _make(sys.argv[1:])
    except (FileNotFoundError, MemoryError, OSError, ValueError) as problem:
        raise SystemExit(f"\nerror: {problem}") from None
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("\nStopped.") from None


def _make(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="oscillove", description="Finds or makes a synth preset from a description.", epilog=HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    parser.add_argument("text", nargs="*", help="the sound you want. Leave it out to stay open and try things")
    parser.add_argument("-n", "--takes", type=int, default=1, choices=range(1, TAKES + 1), metavar="N", help=f"make N versions, up to {TAKES}")
    parser.add_argument("-o", "--out", type=Path, default=Path("patches"), metavar="FOLDER", help="where to save (default: patches)")
    parser.add_argument("-p", "--play", action="store_true", help="play each patch when it is done")
    parser.add_argument("-i", "--install", action="store_true", help="also put it in the synth's own preset browser")
    parser.add_argument("-r", "--refine", action="store_true", help="keep adjusting the patch by ear, for about a minute")
    parser.add_argument("--rounds", type=int, metavar="N", help="how long to refine (default: 4). More follows the words more closely")
    parser.add_argument("-u", "--unique", type=int, default=0, choices=range(101), metavar="0-100", help="how different it should sound from the patch it starts as (default: 0)")
    parser.add_argument("-s", "--synth", choices=("vital", "serum", "lovelysix"), default="vital", help="which synth it is for (default: vital)")
    args = parser.parse_args(argv)
    if args.synth != "vital":
        if args.refine or args.rounds is not None or args.play or args.unique:
            parser.error("--refine, --rounds, --play and --unique only work with Vital")
        if not args.text:
            parser.error("describe a sound")
        return _ready(" ".join(args.text), args)
    args.refine = args.refine or args.rounds is not None
    args.rounds = 4 if args.rounds is None else args.rounds
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    library = _vital_folder() if args.install else None

    maker = _load_maker()
    try:
        text = " ".join(args.text).strip()
        if text:
            for take in range(args.takes):
                _patch(maker, text, take, args, library, args.refine)
        else:
            _stay_open(maker, args, library)
    finally:
        maker.synth.close()


def _ready(text: str, args: argparse.Namespace) -> None:
    from .ready import SYNTHS, installed, pick, save

    library = installed(args.synth) if args.install else None
    for file in pick(args.synth, text, args.takes):
        print(f"{file.stem}, for {SYNTHS[args.synth]}\n  preset   {save(file, args.out)}")
        if library:
            print(f"  installed {save(file, library)}")


def _stay_open(maker, args: argparse.Namespace, library: Path | None) -> None:
    print("\nDescribe a sound, for example: dark pad, slow attack")
    print("Then: Enter for another version, r to refine this one, p to play it, q to quit.")
    text, take, recording = "", 0, None
    while True:
        said = input("\n> ").strip()
        if said.lower() in ("q", "quit", "exit"):
            return
        if said.lower() == "p":
            if recording:
                _play(recording)
            continue
        refine = args.refine
        if said.lower() == "r":
            if not text:
                continue
            refine = True
        elif said:
            text, take = said, 0
        elif text:
            take += 1
        else:
            continue
        try:
            recording = _patch(maker, text, take, args, library, refine)
        except ValueError as problem:
            print(f"That did not work: {problem}")


def _patch(maker, text: str, take: int, args: argparse.Namespace, library: Path | None, refine: bool) -> Path:
    from .generate import save
    from .prompt import read

    def progress(done: int) -> None:
        _status(f"Listening, round {done} of {args.rounds}" if done < args.rounds else "Choosing the best one")

    if not any(letter.isalnum() for letter in text):
        raise ValueError("describe the sound in words")
    _status("Playing candidates" if refine else "Trying it on Vital")
    if refine:
        maker.synth.host.grow()
    patch = maker.from_text(text, args.rounds if refine else 0, take, progress, args.unique / 100)
    _status("")
    preset, recording = save(patch, maker.synth, args.out)
    print(f"{text}" + (f", version {take + 1}" if take else "") + f": {patch.match:.0%} match")
    reading = read(text)
    understood = [reading.text, *(f"not {word}" for word in reading.avoid)]
    understood += [f"{'more' if amount > 0 else 'less'} {knob.replace('_', ' ')}" for knob, amount in reading.lean.items()]
    understood = [{"more attack": "slower attack", "less attack": "faster attack"}.get(part, part) for part in understood]
    if understood != [text.lower()]:
        print(f"  read as  {', '.join(understood)}")
    if patch.unique is not None:
        print(f"  unique   {patch.unique} of 100, asked for {args.unique}")
    if patch.fixed:
        print(f"  repaired {', '.join(patch.fixed)}")
    missed = [word for word, verdict in patch.measured.items() if verdict is False]
    if missed:
        print(f"  missed   {', '.join(missed)} (when measured)" + ("" if refine else ". Refining may help"))
    print(f"  preset   {preset}\n  audio    {recording}")
    if library:
        library.mkdir(parents=True, exist_ok=True)
        print(f"  in Vital {shutil.copy(preset, library)}")
    if args.play:
        _play(recording)
    return recording


def _check(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="oscillove check", description="Says how well a sound fits a description.")
    parser.add_argument("text", help="the description, in quotes")
    parser.add_argument("audio", help="an audio file")
    args = parser.parse_args(argv)
    text, audio = args.text, Path(args.audio)
    if not audio.exists() and (Path(text).exists() or not audio.suffix):  # either order is fine
        text, audio = args.audio, Path(text)
    if not audio.exists():
        raise FileNotFoundError(f"there is no file {audio}")

    import torch
    from pedalboard.io import AudioFile

    with AudioFile(str(audio)) as file:
        sound, rate = torch.from_numpy(file.read(file.frames)), int(file.samplerate)
    result = _load_checker().check(text, sound, rate)
    _status("")
    print(f"{result.match:.0%} match. It sounds like a {result.heard.name}.")
    for word, probability in result.asked.items():
        print(f"  {word}: {probability:.0%}")


def _load_checker():
    _status("Loading. The first time, this downloads 1.4 GB of listening models")
    from .checker import Checker
    from .clap import ClapBackbone
    from .presets import WEIGHTS

    return Checker.load(WEIGHTS / "checker.pt", ClapBackbone())


def _load_maker():
    from .vital import Vital, find_plugin

    plugin = find_plugin()  # before the long part, in case it is missing
    from .generate import Generator
    from .library import Library
    from .presets import WEIGHTS, Presets

    synth = Vital(Presets(), plugin, WORKERS)
    synth.host.warm_up()  # while the listening models load
    maker = Generator(_load_checker(), synth, Library.load(WEIGHTS / "library.pt"))
    _status("")
    return maker


def _status(text: str) -> None:
    """One line that is written over, and left out when the output goes to a file."""
    if sys.stderr.isatty():
        print(f"\r{text + '...' if text else '':78}" + ("" if text else "\r"), end="", file=sys.stderr, flush=True)


def _play(recording: Path) -> None:
    if os.name == "nt":
        import winsound

        winsound.PlaySound(str(recording), winsound.SND_FILENAME)
        return
    player = next((name for name in ("afplay", "paplay", "aplay") if shutil.which(name)), None)
    if player:
        subprocess.run([player, str(recording)], check=False)
    else:
        print(f"No audio player found. Open {recording}")


def _vital_folder() -> Path:
    """Where Vital looks for your own presets."""
    settings = [Path(os.environ.get("APPDATA", "~")) / "vital", Path("~/Library/Application Support/vital"), Path("~/.config/vital"), Path("~/.vital")]
    folders = [Path("~/Documents/Vital").expanduser()]
    for file in (folder.expanduser() / "Vital.config" for folder in settings):
        if file.exists():
            folders.insert(0, Path(json.loads(file.read_text(encoding="utf-8")).get("data_directory") or folders[0]))
    found = next((folder for folder in folders if folder.is_dir()), None)
    if not found:
        raise FileNotFoundError("Vital's preset folder was not found. Open Vital once, or leave out --install.")
    return found / "User" / "Presets"


if __name__ == "__main__":
    main()
