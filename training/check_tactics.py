"""Does the network see when a Tactics card is the best move?

    python -m training.check_tactics find runs/tactics.npz --games 600 --workers 3
    python -m training.check_tactics score runs/tactics.npz battleline/ai runs/new --workers 3

``find`` takes decisions from games between two Veterans in which a Tactics card could be played,
and settles each with a far longer search than General has time for. ``score`` asks how different
weights do on those same decisions: where the network ranks the best move, and whether General
plays it. General only searches the network's first few choices and a few more that a quick look
finds, so a move ranked low can be missed.

The long search uses one set of weights (``--judge``) and shares their mistakes, so it flatters
General with those same weights. To compare two sets fairly, repeat both steps with each as judge.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
from pathlib import Path

import numpy as np

from battleline import Game
from battleline import engine as e
from battleline.ai.net import Observation
from battleline.ai.search import CANDIDATES
from battleline.cards import DESERTER, N_CARDS, N_TROOPS, REDEPLOY, SCOUT, TACTICS, TRAITOR
from training.compare import Side
from training.rate_bots import MAX_ACTIONS, ONE_THREAD

SHARE = 0.15  # of the decisions in a game, so that the ones studied are not all alike
# Rounds of the long search: imagined worlds, decisions played on, and how many moves go through.
FIRST, SECOND, LAST = (16, 2, 16), (128, 12, 4), (800, 12)
FAVOURITES = 4  # the network's own choices always reach the second round


def tactic(action: int) -> int:
    """The Tactics card that ``action`` plays, or -1."""
    if not e.A_TACTIC <= action < e.A_PLACE:
        return -1
    if action < e.A_SCOUT:
        return N_TROOPS + (action - e.A_TACTIC) // e.N_FLAGS
    for card, first in ((TRAITOR, e.A_TRAITOR), (DESERTER, e.A_DESERTER), (REDEPLOY, e.A_REDEPLOY)):
        if action >= first:
            return card
    return SCOUT


def network(side: Side, state):
    """The legal actions and the network's scores for them."""
    o = Observation().update(state)
    return o.ids.copy(), side.nets[0].logits(o.globals, o.flags, o.act, o.act_flag, o.act_card)


def try_out(side: Side, state, actions, worlds: int, depth: int):
    return side.bot.search._results(state, actions, worlds, depth, float("inf"))


def settle(side: Side, state):
    """The best action, and by how much it beats the best of the other sort, with the error."""
    ids, logits = network(side, state)
    worlds, depth, through = FIRST
    look = try_out(side, state, ids, worlds, depth).mean(1)
    ids = ids[np.union1d(np.argsort(-look)[:through], np.argsort(-logits)[:FAVOURITES])]
    is_tactic = np.array([tactic(a) >= 0 for a in ids])
    worlds, depth, through = SECOND
    score = try_out(side, state, ids, worlds, depth).mean(1)
    order = np.argsort(-score)
    # The best Troop and the best Tactics card always go through.
    firsts = [order[is_tactic[order] == sort][:1] for sort in (False, True)]
    final = np.unique(np.concatenate([order[:through], *firsts]))
    result = try_out(side, state, ids[final], *LAST)
    best = result.mean(1).argmax()
    other = np.flatnonzero(is_tactic[final] != is_tactic[final[best]])
    if not len(other):
        return int(ids[final[best]]), np.inf, 0.0
    gap = result[best] - result[other[result[other].mean(1).argmax()]]
    return int(ids[final[best]]), gap.mean(), gap.std() / len(gap) ** 0.5


def find(work):
    folder, seed = work
    rng = np.random.default_rng(seed)
    veteran, judge = Side(folder, "veteran", seed, {}), Side(folder, "general", seed, {})
    game = Game(order=rng.permutation(N_CARDS).tolist(), first=seed % 2)
    found = []
    while not game.over and len(game.actions) < MAX_ACTIONS:
        s = game.state
        chosen = s.phase == e.PLAY and rng.random() < SHARE
        if chosen and any(tactic(a) >= 0 for a in game.legal_actions()):
            found.append((s.copy(), *settle(judge, s)))
        game.play(game.turn, veteran.choose(game))
    return found


def score(work):
    """Rank of the best move, whether General plays it, and what General's choice gives away."""
    judge, folder, state, best, seed = work
    side, judge = Side(folder, "general", seed, {}), Side(judge, "general", seed, {})
    game, own = Game(), e.new_states(1)
    own[0] = state
    game.state = state = own[0]
    ids, logits = network(side, state)
    played = side.choose(game)
    lost = 0.0
    if played != best:
        a, b = try_out(judge, state, np.array([best, played]), *LAST)
        lost = (a - b).mean() / 2  # results run from -1 to 1; this is a chance of winning
    return int((logits > logits[ids == best][0]).sum()), played == best, lost


def report(name, best, clear, results):
    rank, same, lost = results.T
    cards = np.array([tactic(a) for a in best])
    print(f"\n{name}\nbest move            decisions  network's first  in its first {CANDIDATES}"
          "  typical rank  General plays it  gives away")  # fmt: skip
    rows = [("a Troop", cards < 0), ("a Tactics card", cards >= 0),
            ("  and clearly so", (cards >= 0) & clear)]  # fmt: skip
    rows += [(f"  {TACTICS[c - N_TROOPS]}", cards == c) for c in range(N_TROOPS, N_CARDS)]
    for label, chosen in rows:
        n, r = chosen.sum(), rank[chosen]
        if n:
            print(f"{label:20}{n:10}{(r == 0).mean():17.0%}{(r < CANDIDATES).mean():16.0%}"
                  f"{np.median(r) + 1:14.0f}{same[chosen].mean():18.0%}"
                  f"{lost[chosen].mean():12.1%}")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("find", "score"))
    parser.add_argument("decisions", type=Path, help="where the decisions are kept")
    parser.add_argument("weights", nargs="*", help="folders to score")
    parser.add_argument("--judge", default="battleline/ai", help="weights for the long search")
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.environ |= dict.fromkeys(ONE_THREAD, "1")
    with multiprocessing.get_context("spawn").Pool(args.workers, os.nice, (10,)) as pool:
        if args.what == "find":
            found, jobs = [], [(args.judge, args.seed + i) for i in range(args.games)]
            for done, part in enumerate(pool.imap_unordered(find, jobs), 1):
                found += part
                if done % 20 == 0 or done == len(jobs):
                    states, best, lead, error = (np.array(x) for x in zip(*found, strict=True))
                    np.savez(args.decisions, states=states, best=best, lead=lead, error=error)
                    tactics = sum(tactic(a) >= 0 for a in best)
                    print(f"{done} games: {len(best)} decisions, a Tactics card best in {tactics}",
                          flush=True)  # fmt: skip
            return
        data = np.load(args.decisions)
        best, clear = data["best"], data["lead"] > 2 * data["error"]
        for folder in args.weights:
            jobs = [(args.judge, folder, s, a, i)
                    for i, (s, a) in enumerate(zip(data["states"], best, strict=True))]  # fmt: skip
            results = np.array(pool.map(score, jobs, chunksize=8), float)
            report(folder, best, clear, results)


if __name__ == "__main__":
    main()
