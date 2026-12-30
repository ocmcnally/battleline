"""Head-to-head matches between players, many games at once.

python -m training.evaluate runs/latest/policy-00500.npz heuristic
"""

from __future__ import annotations

import argparse
from typing import NamedTuple

import numpy as np
import torch

from battleline.ai.heuristic import scores
from battleline.engine import OVER
from training.model import Actor
from training.selfplay import Encoder, VectorEnv, advance, results


class HeuristicPlayer:
    def choose(self, b, games):
        """Pick a listed action for each game in ``games``."""
        out = np.empty(len(games), np.int64)
        for k, i in enumerate(games):
            o, n = b.offset[i], b.count[i]
            value = np.empty(n)
            scores(b.flags[0, i], b.act[o : o + n], b.act_flag[o : o + n], value)
            out[k] = int(value.argmax())
        return out


class RandomPlayer:
    def __init__(self):
        self.rng = np.random.default_rng(0)

    def choose(self, b, games):
        return (self.rng.random(len(games)) * b.count[games]).astype(np.int64)


class NetPlayer:
    def __init__(self, actor):
        self.actor = actor

    @classmethod
    def load(cls, path):
        actor = Actor()
        with np.load(path) as data:
            actor.load_state_dict(
                {k: torch.from_numpy(v.astype(np.float32)) for k, v in data.items()}
            )
        return cls(actor)

    @torch.no_grad()
    def choose(self, b, games):
        keep = np.isin(b.row, games)
        remap = np.zeros(len(b.turn), np.int64)
        remap[games] = np.arange(len(games))
        row = remap[b.row[keep]]
        logits = self.actor(
            torch.from_numpy(b.globals[0, games]), torch.from_numpy(b.flags[0, games]),
            torch.from_numpy(b.act[keep]), torch.from_numpy(b.act_flag[keep]),
            torch.from_numpy(b.act_card[keep]), torch.from_numpy(row),
        ).numpy()  # fmt: skip
        starts = np.concatenate([[0], np.cumsum(b.count[games])[:-1]])
        return np.array([part.argmax() for part in np.split(logits, starts[1:])], np.int64)


class Match(NamedTuple):
    score: float  # average for the first player: win 1, draw ½
    error: float  # standard error of ``score``
    unfinished: int  # games stopped at the turn limit, each counted as ½


def match(a, b, games: int, seed: int = 0, max_turns: int = 200) -> Match:
    """Play ``a`` against ``b``.

    Every deal is played twice with the seats swapped, which takes out much of the luck. The
    error is computed over those pairs.
    """
    games += games % 2
    states = VectorEnv(games, seed).states
    states[1::2] = states[::2]
    seat_a = np.arange(games) % 2
    result = np.empty(games)
    encoder = Encoder(games)
    live = np.arange(games)
    unfinished = 0
    while len(live):
        batch = encoder.encode(states[live].view(np.recarray))
        choice = np.empty(len(live), np.int64)
        mine = batch.turn == seat_a[live]
        for who, rows in ((a, np.flatnonzero(mine)), (b, np.flatnonzero(~mine))):
            if len(rows):
                choice[rows] = who.choose(batch, rows)
        advance(states, live, batch.ids[np.arange(len(live)), choice])
        # A game has at most 70 turns in which a card is played; the rest are passes.
        late = live[(states.phase[live] != OVER) & (states.ply[live] >= max_turns)]
        result[late] = 0.5
        unfinished += len(late)
        live = np.setdiff1d(live, late, assume_unique=True)
        ended = live[states.phase[live] == OVER]
        if len(ended):
            points = np.empty(len(ended))
            results(states, ended, seat_a[ended], points)
            result[ended] = 0.5 + 0.5 * points
            live = live[states.phase[live] != OVER]
    pairs = result.reshape(-1, 2).mean(1)
    error = float(pairs.std() / max(len(pairs) - 1, 1) ** 0.5)
    return Match(float(pairs.mean()), error, unfinished)


def play_match(a, b, games: int, seed: int = 0) -> float:
    return match(a, b, games, seed).score


def player(name: str):
    return {"heuristic": HeuristicPlayer, "random": RandomPlayer}.get(
        name, lambda: NetPlayer.load(name)
    )()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = match(player(args.a), player(args.b), args.games, args.seed)
    print(
        f"{args.a} scores {result.score:.1%} against {args.b} (standard error {result.error:.1%})"
    )
    if result.unfinished:
        print(f"{result.unfinished} games hit the turn limit and count as half a point")


if __name__ == "__main__":
    main()
