"""Measure how far apart the computer players are, by letting them play each other.

    python -m training.rate_bots --games 2000
    python -m training.rate_bots --level general    # only one that changed

Every pair plays each deal twice with the seats swapped. The results give relative ratings only:
they become numbers on a scale by calling the anchor 1200, which is a choice, not a finding.
The server starts from these ratings and moves them with the results of games against people.
See docs/RATINGS.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import os
import random
import time

from battleline import Game
from battleline.ai.bot import LEVELS, Bot
from battleline.cards import N_CARDS
from server.bots import MEASURED, identity
from server.estimate import fit

ANCHOR, ANCHOR_RATING = "recruit", 1200
UNKNOWN = (ANCHOR_RATING, 2000)  # wide enough to leave everything to the results
MAX_ACTIONS = 600  # two players can pass forever; such a game counts as half a win each
DEALS_PER_JOB = 10
ONE_THREAD = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
)  # fmt: skip


def play(bots: list[Bot], order: list[int], first: int) -> float:
    """What the player in seat 0 scores."""
    game = Game(first=first, order=order)
    while not game.over and len(game.actions) < MAX_ACTIONS:
        game.play(game.turn, bots[game.turn].choose(game))
    return 0.5 if game.winner is None else float(game.winner == 0)


def job(work: tuple[str, str, int]) -> tuple[str, str, float, int]:
    a, b, seed = work
    luck = random.Random(f"{a} {b} {seed}")
    one, two = Bot(a, luck.getrandbits(32)), Bot(b, luck.getrandbits(32))
    score = 0.0
    for _ in range(DEALS_PER_JOB):
        order = luck.sample(range(N_CARDS), N_CARDS)
        score += play([one, two], order, 0) + 1 - play([two, one], order, 0)
    return a, b, score, 2 * DEALS_PER_JOB


def measure(pairs, games: int, workers: int, seed: int) -> list[tuple[str, str, float, int]]:
    jobs = [(a, b, seed + i) for i in range(-(-games // (2 * DEALS_PER_JOB))) for a, b in pairs]
    os.environ |= dict.fromkeys(ONE_THREAD, "1")  # the workers inherit it before loading numpy
    total: dict[tuple[str, str], list] = {}
    began = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(workers, os.nice, (10,)) as pool:
        for done, (a, b, score, n) in enumerate(pool.imap_unordered(job, jobs), 1):
            tally = total.setdefault((a, b), [0.0, 0])
            tally[0] += score
            tally[1] += n
            if done % 20 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} jobs, {time.monotonic() - began:.0f} s", flush=True)
    return [(a, b, score, n) for (a, b), (score, n) in total.items()]


def saved(anchor: str) -> dict[str, dict]:
    """Earlier measurements, which hold for as long as the scale has the same anchor."""
    old = json.loads(MEASURED.read_text()) if MEASURED.exists() else {}
    return old["bots"] if old.get("anchor") == anchor else {}


def save(ratings: dict[str, dict], anchor: str) -> None:
    bots = saved(anchor)
    for name, new in ratings.items():
        if name not in bots or new["games"] >= bots[name]["games"]:
            bots[name] = new
    MEASURED.write_text(json.dumps({"anchor": anchor, "bots": bots}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=1000, help="for each pair of bots")
    parser.add_argument("--level", choices=LEVELS, help="measure this one against the others only")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="print the ratings, save nothing")
    args = parser.parse_args()

    pairs = [p for p in itertools.combinations(LEVELS, 2) if args.level in (None, *p)]
    results = measure(pairs, args.games, args.workers, args.seed)
    known = saved(identity(ANCHOR)) if args.level else {}
    priors = {}
    for level in LEVELS:
        old = known.get(identity(level)) if level != args.level else None
        priors[level] = (old["rating"], old["error"]) if old else UNKNOWN
    priors[ANCHOR] = (ANCHOR_RATING, 0)
    fitted = fit(results, priors)

    print()
    for a, b, score, n in results:
        expected = 1 / (1 + 10 ** ((fitted[b][0] - fitted[a][0]) / 400))
        print(
            f"{a} scored {score / n:.1%} against {b} in {n} games; the ratings say {expected:.1%}"
        )
    print(f"\n{ANCHOR} is {ANCHOR_RATING} by definition. The others, relative to it (95% range):")
    ratings = {}
    for level, (rating, error) in fitted.items():
        if args.level not in (None, level):
            continue
        played = sum(n for a, b, _, n in results if level in (a, b))
        ratings[identity(level)] = {
            "rating": round(rating), "error": round(error, 1), "games": played,
        }  # fmt: skip
        print(f"  {identity(level)}  {rating:.0f} ± {2 * error:.0f}")
    if not args.dry_run:
        save(ratings, identity(ANCHOR))
        print(f"Saved to {MEASURED}")


if __name__ == "__main__":
    main()
