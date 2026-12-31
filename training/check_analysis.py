"""Is the game analysis right? Measures what ``battleline/ai/analysis.py`` claims.

    python -m training.check_analysis --games 24

Bots play each other and every decision is graded. Then:

- Calibration: when equal players reach positions given 70%, do they win about 70%?
- Players: do stronger bots give away less? The review page shows these figures (``TYPICAL``).
- Repeatability: does a second analysis with other imagined deals agree?
- Truth: play the graded move and the suggested one out to the end of the game, without the
  critic, on new deals. How much more often does the suggestion win?
- Luck: when equal players meet, does a player favored by 10 points win 10 points more often?
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from battleline.ai.analysis import BEST, GRADES, Analyst
from battleline.ai.bot import Bot, _policy, _value, analyst
from battleline.cards import N_CARDS
from battleline.engine import PLAY
from battleline.game import Game

PAIRS = [("recruit", "veteran"), ("general", "veteran"), ("recruit", "general")]
NAMES = [BEST, *(name for _, name in reversed(GRADES))]
TO_THE_END = 400  # decisions; more than any game has
PLAYOUTS = 200


def calibrate(seed: int):
    """A few positions from a game between two equal players, with their chances and the result."""
    rng = np.random.default_rng(seed)
    game = Game(order=rng.permutation(N_CARDS).tolist(), first=seed % 2)
    bot = Bot("veteran", seed=seed)
    chances = []
    while not game.over:
        if game.state.phase == PLAY and rng.random() < 0.12:
            action = Bot("veteran", seed=seed).choose(game)
            verdict = analyst().judge(game.state, action, seed)
            first = verdict.best if verdict else -1
            chances.append(analyst().chance(game.state, 0, seed, first))
        game.play(game.turn, bot.choose(game))
    return [(c, 0.5 if game.winner is None else float(game.winner == 0)) for c in chances]


def fortune(seed: int):
    """The first player's luck in a game between two equal players, and the result."""
    rng = np.random.default_rng(seed)
    game = Game(order=rng.permutation(N_CARDS).tolist(), first=0)
    bot = Bot("veteran", seed=seed)
    luck = analyst().deal_luck(game.state)
    while not game.over:
        action = bot.choose(game)
        drawn = analyst().luck(game.state, action) or 0.0
        luck += drawn if game.turn == 0 else -drawn
        game.play(game.turn, action)
    return luck, 0.5 if game.winner is None else float(game.winner == 0)


def study(seed: int):
    rng = np.random.default_rng(seed)
    levels = PAIRS[seed % len(PAIRS)]
    game = Game(order=rng.permutation(N_CARDS).tolist(), first=seed // len(PAIRS) % 2)
    bots = [Bot(level, seed=seed) for level in levels]
    to_the_end = Analyst(_policy("network"), _value(), depth=TO_THE_END)
    moves = []
    turns = Counter()
    while not game.over:
        s = game.state
        action = bots[game.turn].choose(game)
        verdict = analyst().judge(s, action, seed)
        if verdict:
            again = truth = None
            if rng.random() < 0.25:
                again = analyst().judge(s, action, seed + 10_000).grade
            if verdict.grade != BEST and (
                verdict.grade not in ("good", "fine") or rng.random() < 0.5
            ):
                luck = rng.random((PLAYOUTS, N_CARDS))
                a, b = (to_the_end._results(s, x, luck) for x in (verdict.best, action))
                truth = float((a - b).mean())
            moves.append((levels[game.turn], verdict.grade, verdict.loss, again, truth))
        mover, turn = game.turn, int(s.ply)
        game.play(mover, action)
        turns[levels[mover]] += game.over or int(game.state.ply) != turn
    return moves, turns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        chances = np.array(
            [row for part in pool.map(calibrate, range(args.games * 15)) for row in part]
        )
        lucks = np.array(list(pool.map(fortune, range(args.games * 15))))
        studies = list(pool.map(study, range(args.games)))
    moves = [row for part, _ in studies for row in part]
    turns = sum((count for _, count in studies), Counter())

    print("Chance of winning, both hands known    positions  predicted  won")
    for low in np.arange(0, 1, 0.2):
        rows = chances[(chances[:, 0] >= low) & (chances[:, 0] < low + 0.2 + 1e-9)]
        if len(rows):
            print(f"{low:>30.0%} to {low + 0.2:>4.0%} {len(rows):10}"
                  f"{rows[:, 0].mean():11.0%}{rows[:, 1].mean():6.0%}")  # fmt: skip

    print(
        "\nplayer    decisions  given away per game  per turn" + "".join(f"{n:>9}" for n in NAMES)
    )
    for level in ("recruit", "veteran", "general"):
        mine = [m for m in moves if m[0] == level]
        seats = sum(level in PAIRS[g % len(PAIRS)] for g in range(args.games))
        count = Counter(m[1] for m in mine)
        lost = sum(m[2] for m in mine if m[1] != BEST)
        print(f"{level:10}{len(mine):9}{lost / seats:21.2f}{lost / turns[level]:10.2%}"
              + "".join(f"{count[n] / len(mine):9.1%}" for n in NAMES))  # fmt: skip

    print("\nfirst grade   second grade, other imagined deals")
    table = defaultdict(Counter)
    for _, grade, _, again, _ in moves:
        if again:
            table[grade][again] += 1
    for name in NAMES:
        print(f"{name:12}" + "".join(f"{table[name][n]:5} {n}" for n in NAMES))

    print("\ngrade       moves  loss shown  loss when played to the end")
    for name in NAMES[1:]:
        rows = np.array([(m[2], m[4]) for m in moves if m[1] == name and m[4] is not None])
        if len(rows) > 1:
            error = rows[:, 1].std() / (len(rows) - 1) ** 0.5
            wrong = (rows[:, 1] <= 0).mean()
            print(f"{name:12}{len(rows):5}{rows[:, 0].mean():12.1%}{rows[:, 1].mean():12.1%}"
                  f" ± {error:.1%}  ({wrong:.0%} show no loss)")  # fmt: skip

    print("\nluck of the first player    games   won")
    for low, high in ((-9, -0.4), (-0.4, -0.2), (-0.2, 0), (0, 0.2), (0.2, 0.4), (0.4, 9)):
        won = lucks[(lucks[:, 0] >= low) & (lucks[:, 0] < high), 1]
        if len(won):
            print(f"{max(low, -1):>10.0%} to {min(high, 1):>5.0%}{len(won):14}{won.mean():6.0%}")
    slope = np.polyfit(lucks[:, 0], lucks[:, 1], 1)[0]
    print(f"each point of luck was worth {slope:.2f} points of winning")


if __name__ == "__main__":
    main()
