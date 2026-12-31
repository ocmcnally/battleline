"""Play General with one set of weights against General with another, exactly as in a real game.

    python -m training.compare runs/new battleline/ai --games 400 --workers 6

Each argument is a folder holding ``policy*.npz`` and ``value*.npz`` (the last of each is used).
``training.evaluate`` is far quicker but searches in a plainer way than the game does. Every deal
is played twice with the seats swapped, and the running result is printed as it goes.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import random
from pathlib import Path

import numpy as np

from battleline import Game
from battleline.ai import bot
from battleline.ai.analysis import Analyst
from battleline.ai.net import PolicyNet
from battleline.ai.search import ValueNet
from battleline.cards import N_CARDS
from training.rate_bots import MAX_ACTIONS, ONE_THREAD


class Side:
    """A bot with its own weights. ``Bot`` finds them through its module, so switch them there."""

    def __init__(self, folder: str, level: str, seed: int, settings: dict):
        policy, value = (sorted(Path(folder).glob(f"{k}*.npz"))[-1] for k in ("policy", "value"))
        self.nets = PolicyNet.load(policy), ValueNet.load(value)
        self.analyst = Analyst(*self.nets)
        self.heuristic = bot._policy("heuristic")
        self._switch()
        self.bot = bot.Bot(level, seed)
        if self.bot.search:
            self.bot.search.seconds = float("inf")  # a busy machine must not make it play worse
        for name, number in settings.items():
            setattr(self.bot if name == "temperature" else self.bot.search, name, number)

    def _switch(self):
        bot._policy = lambda kind: self.nets[0] if kind == "network" else self.heuristic
        bot._value = lambda: self.nets[1]
        bot.analyst = lambda: self.analyst

    def choose(self, game) -> int:
        self._switch()
        return self.bot.choose(game)


def pair(work) -> float | None:
    """The first side's average over one deal played from both seats; None if a game hung."""
    folders, level, settings, seed = work
    luck = random.Random(seed)
    order = luck.sample(range(N_CARDS), N_CARDS)
    total = 0.0
    for seat in range(2):
        sides = [
            Side(folder, level, luck.getrandbits(32), own)
            for folder, own in zip(folders, settings, strict=True)
        ]
        game = Game(first=0, order=order)
        while not game.over:
            if len(game.actions) >= MAX_ACTIONS:
                return None
            game.play(game.turn, sides[game.turn ^ seat].choose(game))
        total += 0.5 if game.winner is None else float(game.winner == seat)
    return total / 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--level", choices=bot.LEVELS, default="general")
    parser.add_argument("--games", type=int, default=400)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tau", type=float, nargs=2, help="trust in the search, for each side")
    parser.add_argument("--temperature", type=float, nargs=2, help="randomness, for each side")
    args = parser.parse_args()
    settings = [{}, {}]
    for name in ("tau", "temperature"):
        for own, number in zip(settings, getattr(args, name) or (), strict=False):
            own[name] = number
    jobs = [((args.a, args.b), args.level, settings, args.seed + i) for i in range(args.games // 2)]
    os.environ |= dict.fromkeys(ONE_THREAD, "1")
    scores, hung = [], 0
    with multiprocessing.get_context("spawn").Pool(args.workers, os.nice, (10,)) as pool:
        for score in pool.imap_unordered(pair, jobs):
            hung += score is None
            if score is not None:
                scores.append(score)
            if len(scores) % 20 == 0 or len(scores) + hung == len(jobs):
                error = np.std(scores) / max(len(scores) - 1, 1) ** 0.5
                print(
                    f"{args.a} scores {np.mean(scores):.1%} ± {error:.1%} against {args.b} "
                    f"in {2 * len(scores)} games ({hung} deals unfinished)", flush=True,
                )  # fmt: skip


if __name__ == "__main__":
    main()
