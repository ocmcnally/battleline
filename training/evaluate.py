"""Head-to-head matches between players, many games at once.

python -m training.evaluate runs/latest/policy-00500.npz heuristic
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from battleline.ai.heuristic import scores
from training.model import Actor
from training.selfplay import VectorEnv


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


def play_match(a, b, games: int, seed: int = 0) -> float:
    """Average score of ``a`` (win 1, draw ½), seats split evenly. Standard error ≈ ½/√games."""
    env = VectorEnv(games, seed)
    seat_a = np.arange(games) % 2
    result = np.full(games, np.nan)
    while np.isnan(result).any():
        batch = env.encode()
        live = np.isnan(result)
        choice = np.zeros(games, np.int64)
        for player, mine in ((a, batch.turn == seat_a), (b, batch.turn != seat_a)):
            rows = np.flatnonzero(mine & live)
            if len(rows):
                choice[rows] = player.choose(batch, rows)
        reward, done = env.step(choice)
        ended = np.flatnonzero(done.astype(bool) & live)
        sign = np.where(batch.turn[ended] == seat_a[ended], 1.0, -1.0)
        result[ended] = 0.5 + 0.5 * reward[ended] * sign
    return float(result.mean())


def player(name: str):
    return {"heuristic": HeuristicPlayer, "random": RandomPlayer}.get(
        name, lambda: NetPlayer.load(name)
    )()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--games", type=int, default=2000)
    args = parser.parse_args()
    score = play_match(player(args.a), player(args.b), args.games)
    print(f"{args.a} scores {score:.1%} against {args.b} (±{0.98 / args.games**0.5:.1%})")


if __name__ == "__main__":
    main()
