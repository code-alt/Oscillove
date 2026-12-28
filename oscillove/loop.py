"""Closed loop: play patches on the synth, score the sound, breed the best ones, repeat."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .acoustics import measure
from .checker import Checker
from .library import QUIETEST_PEAK
from .prompt import read
from .synth import Phrase, Synth
from .words import WORDS, find_words, judge

# (batch, channels, samples) and the phrase they play -> (batch,), higher is better
Objective = Callable[[Tensor, Phrase], Tensor]
MISSED_WORD = 4.0  # what it costs, in logits, when a measurement contradicts a word that was asked for
UNASKED = 2.0  # and when it finds something nobody asked for


@dataclass(frozen=True)
class Found:
    vectors: Tensor  # best first
    scores: Tensor  # averaged over every phrase each one was tried on, plus the prior
    history: list[float]  # average score of the surviving patches after each round


def text_objective(checker: Checker, text: str, unwanted: Sequence[str] = ()) -> Objective:
    """Reward sounds that the checker thinks fit the text and that measure up to its known words.

    Any model can be fooled, and a search will find the sounds that do it. The
    measurements cannot be fooled that way, but only cover known words. Together they close most gaps.
    """
    reading = read(text)
    with torch.no_grad():
        wanted = checker.backbone.embed_text([reading.text])
    words, avoid = ([list(WORDS).index(word) for word in part] for part in (find_words(reading.text), reading.avoid))
    extras = [list(WORDS).index(word) for word in unwanted if word not in reading.avoid]

    @torch.no_grad()
    def score(audio: Tensor, phrase: Phrase) -> Tensor:
        fit = checker.match(wanted, checker.backbone.embed_audio(audio))[0]  # logits: percentages flatten out
        if words or avoid or extras:
            heard = judge(torch.stack([measure(clip, phrase, checker.cfg.sample_rate) for clip in audio]))
            fit = fit - MISSED_WORD * ((1 - heard[:, words]).sum(1) + heard[:, avoid].sum(1))
            fit = fit - UNASKED * heard[:, extras].sum(1)
        return fit

    return score


def search(
    objective: Objective,
    synth: Synth,
    start: Tensor,
    phrase: Callable[[], Phrase],
    prior: Callable[[Tensor], Tensor] = lambda vectors: torch.zeros(len(vectors)),
    rounds: int = 10,
    population: int = 40,
    seed: int = 0,
    limit: Callable[[Tensor], Tensor] = lambda vectors: vectors,
    progress: Callable[[int], None] = lambda done: None,
) -> Found:
    """Evolve from the start patches. Each round plays a new phrase, so only the timbre can win.

    `prior` is added to every score: what is known about a patch before it is heard. `limit` puts back whatever
    must not change.
    """
    generator = torch.Generator().manual_seed(seed)
    menus = torch.tensor([bool(param.values) for param in synth.params])
    keep = max(4, population // 3)
    pool, totals, plays = start[:population], torch.zeros(len(start[:population])), 0
    counts = torch.zeros(len(pool))
    history = []
    for _ in range(rounds):
        if plays:
            children = limit(_breed(pool, menus, population - len(pool), generator))
            pool = torch.cat([pool, children])
            totals = torch.cat([totals, torch.zeros(len(children))])
            counts = torch.cat([counts, torch.zeros(len(children))])
        totals, counts = totals + score_patches(objective, synth, pool, phrase()), counts + 1
        plays += 1
        scores = totals / counts + prior(pool)
        best = scores.topk(min(keep, len(pool))).indices
        pool, totals, counts, scores = pool[best], totals[best], counts[best], scores[best]
        history.append(float(scores.mean()))
        progress(plays)
    if history[-1] == float("-inf"):
        raise ValueError("every patch was too quiet")
    return Found(pool, scores, history)


def score_patches(objective: Objective, synth: Synth, vectors: Tensor, phrase: Phrase) -> Tensor:
    audio = synth.render([synth.build(vector) for vector in vectors], [phrase] * len(vectors))
    audible = (audio.abs().amax((1, 2)) > QUIETEST_PEAK) & audio.isfinite().all(2).all(1)
    scores = torch.full((len(vectors),), float("-inf"))
    if audible.any():
        scores[audible] = objective(audio[audible], phrase)
    return scores


def _breed(parents: Tensor, menus: Tensor, count: int, generator: torch.Generator) -> Tensor:
    """Differential evolution: move one parent by the difference between two others."""
    a, b, c = (parents[torch.randint(len(parents), (count,), generator=generator)] for _ in range(3))
    size = a.shape
    moved = a + 0.6 * (b - c) + 0.03 * torch.randn(size, generator=generator)
    mixed = torch.where(menus, b, moved)  # a menu has no in-between, so take the other parent's pick
    child = torch.where(torch.rand(size, generator=generator) < 0.5, mixed, a)
    fresh = torch.rand(size, generator=generator)
    return torch.where(torch.rand(size, generator=generator) < 0.02, fresh, child).clamp(0, 1)
