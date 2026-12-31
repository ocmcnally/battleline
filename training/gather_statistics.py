"""Statistics about play, from games of General against itself: what the Statistics page shows.

    caffeinate -i python -m training.gather_statistics --games 800

Run it again after the network changes. It works in three steps:

1. Play. This takes nearly all the time, so games are kept in ``runs/statistics/`` and a second run
   with the same bot only adds what is missing. Interrupting it loses nothing.
2. Measure every game. Cards are compared by results: which card comes off a deck is chance, so
   "how did whoever drew it do?" is fair to every card, and "how did whoever played it do?" is not.
   See ``by_result``. Which deck to draw from is General's choice, so results can't compare the
   decks. There the critic, which sees both hands, judges the same position once for every card
   that could have come, and a few positions a game are played out to the end by the network alone
   to correct it: see ``Sums.corrected``. The network plays some Tactics cards badly, so this
   probably undervalues them.
3. Add up, with a standard error for every number, and write ``client/src/statistics.json``.

A standard error treats each game as one observation, since what happens within a game hangs
together. Rankings count only differences of more than two standard errors: see ``rank``.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import multiprocessing
import os
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from battleline import engine as e
from battleline.ai import bot as ai
from battleline.ai import features as ft
from battleline.ai.analysis import Analyst, _draw_each
from battleline.ai.search import UNDECIDED, outcome
from battleline.cards import ALEXANDER, DARIUS, FOG, MUD, N_CARDS, N_TROOPS, TACTICS
from battleline.formations import CATEGORY_NAMES, PHALANX, WEDGE, strength
from battleline.game import Game

ROOT = Path(__file__).parent.parent
OUT = ROOT / "client/src/statistics.json"
KEPT = ROOT / "runs/statistics"

CANDIDATES = 8  # moves General examines
MAX_ACTIONS = 600  # two players can pass forever
TO_THE_END = 400  # decisions; more than any game has
LAST_TURN = 25  # a player's own; 88% of games are over by then
STAGES = (5, 10, 15)  # a player's own turns: 1-5, 6-10, 11-15, and the rest
PLAYOUTS = 24
PLAYED_OUT = 2  # draws a game that are played out to the end
ONE_THREAD = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
)  # fmt: skip


# ── Playing ──────────────────────────────────────────────────────────────────


def general(seed: int) -> ai.Bot:
    bot = ai.Bot("general", seed)
    bot.search.candidates = CANDIDATES
    bot.search.seconds = 60.0  # a busy machine must not make it play worse
    return bot


def bot_id() -> str:
    """Changes whenever the bot might play differently."""
    settings = {k: v for k, v in vars(general(0).search).items() if isinstance(v, int | float)}
    digest = hashlib.sha256(repr(sorted(settings.items())).encode())
    for path in (ai.WEIGHTS, ai.VALUE_WEIGHTS):
        digest.update(path.read_bytes())
    return f"general-{digest.hexdigest()[:8]}"


def play(seed: int) -> dict:
    game = Game(order=np.random.default_rng(seed).permutation(N_CARDS).tolist())
    bot = general(seed)
    while not game.over and len(game.actions) < MAX_ACTIONS:
        game.play(game.turn, bot.choose(game))
    return {"seed": seed, "order": game.order, "actions": game.actions}


def _step_back() -> None:
    """Let everything else on the machine go first."""
    os.nice(max(0, 10 - os.nice(0)))


def spread(job, work, workers: int, label: str):
    """``job`` for each item, in low-priority processes, reporting progress."""
    os.environ |= dict.fromkeys(ONE_THREAD, "1")  # the workers inherit it before loading numpy
    work, began = list(work), time.monotonic()
    every = max(1, len(work) // 20)
    with multiprocessing.get_context("spawn").Pool(workers, _step_back) as pool:
        for done, result in enumerate(pool.imap_unordered(job, work), 1):
            yield result
            if done % every == 0 or done == len(work):
                print(f"{label}: {done}/{len(work)}, {time.monotonic() - began:.0f} s", flush=True)


def games(count: int, workers: int) -> list[dict]:
    """The first ``count`` games of this bot, played now unless they were before."""
    path = KEPT / f"{bot_id()}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    # A run that was cut short may have left half a line.
    lines = path.read_text().splitlines() if path.exists() else []
    known = {g["seed"]: g for g in (json.loads(x) for x in lines if x.endswith("}"))}
    missing = [seed for seed in range(count) if seed not in known]
    if missing:
        with path.open("a") as file:
            file.write("\n" if lines and not lines[-1].endswith("}") else "")
            for game in spread(play, missing, workers, "played"):
                known[game["seed"]] = game
                file.write(json.dumps(game) + "\n")
                file.flush()
    return [known[seed] for seed in range(count)]


# ── Judging ──────────────────────────────────────────────────────────────────


@functools.cache
def to_the_end() -> Analyst:
    """Plays games out with the network alone, which needs no critic."""
    return Analyst(ai.analyst().policy, ai.analyst().value, depth=TO_THE_END)


def chances(states: list, player: int) -> np.ndarray:
    """The critic's chance of winning for ``player`` in each position."""
    n = len(states)
    g = np.zeros((2, n, ft.N_GLOBAL), np.float32)
    flags = np.zeros((2, n, e.N_FLAGS, ft.N_FLAG), np.float32)
    known, mover = np.full(n, UNDECIDED), np.empty(n, np.int64)
    for i, s in enumerate(states):
        mover[i] = s.turn
        if s.phase == e.OVER:
            known[i] = outcome(s, player)
        for p in range(2):
            ft.observe(s, s.turn if p == 0 else 1 - s.turn, g[p, i], flags[p, i])
    judged = np.where(mover == player, 1.0, -1.0) * ai.analyst().value(g, flags)
    return 0.5 + 0.5 * np.where(known == UNDECIDED, judged, known)


def after_each_draw(s, deck: int) -> tuple[np.ndarray, np.ndarray]:
    """Every card left in ``deck``, and the mover's chance of winning after drawing it."""
    cards = s.deck[deck, : s.deck_n[deck]].astype(np.int64)
    n = len(cards)
    g = np.zeros((2, n, ft.N_GLOBAL), np.float32)
    flags = np.zeros((2, n, e.N_FLAGS, ft.N_FLAG), np.float32)
    result, mover = np.empty(n), np.empty(n, np.int64)
    _draw_each(s, e.A_DECK + deck, cards, e.new_states(1), g, flags, result, mover)
    judged = np.where(mover == s.turn, 1.0, -1.0) * ai.analyst().value(g, flags)
    return cards, 0.5 + 0.5 * np.where(result == UNDECIDED, judged, result)


def copy(state):
    s = e.new_states(1)
    s[0] = state
    return s[0]


def with_draw(state, card: int):
    """The position after the mover drew ``card``."""
    s = copy(state)
    d = 0 if card < N_TROOPS else 1
    top = s.deck_n[d] - 1
    s.deck[d, np.flatnonzero(s.deck[d] == card)[0]] = s.deck[d, top]
    s.deck[d, top] = card
    e.apply(s, e.A_DECK + d)
    ft.auto_claim(s)
    return s


def with_flag(state, flag: int, player: int):
    """The position if ``player`` had already claimed ``flag``."""
    s = copy(state)
    s.claimed[flag] = player
    if e._has_won(s, player):
        s.winner, s.phase = player, e.OVER
    return s


def played_out(state, player: int, luck) -> float:
    """How often ``player`` wins from here, over new deck orders."""
    if state.phase == e.OVER:
        return 0.5 + 0.5 * outcome(state, player)
    won = float(to_the_end()._results(state, -1, luck, face_up=True).mean())
    return won if state.turn == player else 1 - won


# ── Measuring one game ───────────────────────────────────────────────────────


class Tally:
    """Sums and counts by key, from which every average on the page is made."""

    def __init__(self):
        self.rows = defaultdict(lambda: [0.0, 0.0])

    def add(self, *key, value: float, weight: float = 1.0):
        row = self.rows["/".join(map(str, key))]
        row[0] += value * weight
        row[1] += weight


def stage(turn: int) -> int:
    return int(np.searchsorted(STAGES, turn))


def measure(record: dict) -> dict:
    """What one game adds to every statistic. Seat 0 went first."""
    game = Game(order=record["order"])
    s, t = game.state, Tally()
    rng = np.random.default_rng(record["seed"] + 1_000_000)
    seen_ply = -1
    path = []  # the first player's chance at the start of every turn
    leads = []  # and how many Flags they were ahead by
    drawn_luck = 0.0
    first_claim = None
    drawn = []  # cards that came by chance, with what could be told before
    checks = []  # positions to play out, a few of which are chosen at random

    for action in record["actions"]:
        me, turn = int(s.turn), int(s.ply) // 2 + 1
        if s.phase == e.PLAY and s.ply != seen_ply:
            seen_ply = int(s.ply)
            path.append(float(chances([s], 0)[0]))
            leads.append(game.flags_won(0) - game.flags_won(1))

        if e.A_DECK <= action < e.A_RETURN:
            deck = action - e.A_DECK
            card = int(s.deck[deck, s.deck_n[deck] - 1])
            luck = ai.analyst().luck(s, action)
            drawn_luck += luck if me == 0 else -luck
            # Scout's own draws are left out, since those cards may go back, and so are cards that
            # Scout put back, which didn't come by chance.
            if s.phase == e.DRAW and not s.known_top[:, deck].any():
                cards, after = after_each_draw(s, deck)
                left = np.bincount(_kind(cards), minlength=10)
                drawn.append((deck, me, int(_kind(card)), left, float(after.mean()), drawn_luck))
            if s.phase == e.DRAW and min(s.deck_n) > 0 and not s.known_top.any():
                _measure_draw(t, s, action, turn)
                checks.append(copy(s))
        elif e.A_CLAIM <= action < e.A_END:
            if first_claim is None:
                first_claim = me
                _measure_first_flag(t, s, rng)
        elif action < e.A_TACTIC:
            flag = action % e.N_FLAGS
            if turn <= 3:
                for d in range(5):
                    t.add("early_flag", d, value=abs(flag - 4) == d)
        game.play(me, action)

    for i in rng.integers(len(checks), size=PLAYED_OUT if checks else 0):
        _play_out_draw(t, checks[i], len(checks) / PLAYED_OUT, rng)
    _measure_tactics_drawn(t, record)
    _measure_end(t, game, path, leads, first_claim)
    won = 0.5 if game.winner is None else float(game.winner == 0)
    return {
        "tally": dict(t.rows),
        "drawn": [
            _drawn_result(*d, won=won if d[1] == 0 else 1 - won, total_luck=drawn_luck)
            for d in drawn
        ],
        "won": won,
        "luck": drawn_luck,
        "start": path[0],
    }


def _kind(card):
    """Which of the ten Tactics cards, or which of the ten Troop values, counting from 0."""
    return np.where(np.asarray(card) < N_TROOPS, card % 10, card - N_TROOPS)


def _drawn_result(deck, player, kind, left, before, luck_so_far, *, won, total_luck) -> dict:
    """One draw and how the game ended for its player.

    ``surprise`` is the result less the chance before the draw and the luck of all later draws.
    Neither depends on the card that came, whatever the critic thinks of it, so taking them off
    favours no card. It only removes noise.
    """
    later = total_luck - luck_so_far
    surprise = won - before - (later if player == 0 else -later)
    return {"deck": deck, "kind": kind, "left": left, "won": won, "surprise": surprise}


def _measure_draw(t, s, action, turn):
    """Compare the two decks in this one position, and note which one was chosen."""
    _add_gap(t, "critic", s, _judged_gap(s))
    took = action == e.A_DECK + 1
    t.add("took_tactic", "turn", min(turn, 20), value=took)
    t.add("took_tactic", "all", value=took)
    t.add("took_tactic", "held", min(int(s.hand[s.turn, N_TROOPS:].sum()), 3), value=took)


def _measure_tactics_drawn(t, record):
    """Who has drawn a Tactics card by the end of each of their own turns, and how many.

    Scout's draws count too. Every player counts for every turn: after the game is over, they stay
    at what they had drawn by then. So the share can only rise.
    """
    game = Game(order=record["order"])
    turns = [], []  # each player's own turns in which they drew one
    for action in record["actions"]:
        if action == e.A_DECK + 1:
            turns[game.turn].append(int(game.state.ply) // 2 + 1)
        game.play(game.turn, action)
    for mine in turns:
        for turn in range(1, LAST_TURN + 1):
            drawn = sum(when <= turn for when in mine)
            t.add("has_drawn_tactic", turn, value=drawn > 0)
            t.add("tactics_drawn", turn, value=drawn)


def _judged_gap(s) -> float:
    """The average Tactics card against the average Troop card here, according to the critic."""
    return after_each_draw(s, 1)[1].mean() - after_each_draw(s, 0)[1].mean()


def _add_gap(t, how, s, gap, weight=1.0):
    for key in ("deck/all", f"deck_stage/{stage(int(s.ply) // 2 + 1)}"):
        t.add(how, key, value=gap, weight=weight)


def _play_out_draw(t, s, weight, rng):
    """The same comparison by playing on to the end, next to what the critic says here."""
    luck, me = rng.random((PLAYOUTS, N_CARDS)), int(s.turn)
    left = s.deck[0, : s.deck_n[0]]
    troops, counts = [], []
    for v in np.unique(left % 10):
        same = left[left % 10 == v]
        troops.append(played_out(with_draw(s, int(rng.choice(same))), me, luck))
        counts.append(len(same))
    tactics = [played_out(with_draw(s, int(c)), me, luck) for c in s.deck[1, : s.deck_n[1]]]
    _add_gap(t, "played", s, np.mean(tactics) - np.average(troops, weights=counts), weight)
    _add_gap(t, "critic_there", s, _judged_gap(s), weight)


def _measure_first_flag(t, s, rng):
    """What each Flag is worth just before the first one is claimed: mine instead of theirs."""
    me = int(s.turn)
    luck = rng.random((PLAYOUTS // 2, N_CARDS))
    mine = [with_flag(s, f, me) for f in range(e.N_FLAGS)]
    theirs = [with_flag(s, f, 1 - me) for f in range(e.N_FLAGS)]
    swing = chances(mine, me) - chances(theirs, me)
    for f in range(e.N_FLAGS):
        t.add("flag_worth", abs(f - 4), value=swing[f])
        truth = played_out(mine[f], me, luck) - played_out(theirs[f], me, luck)
        t.add("flag_played", abs(f - 4), value=truth)


def _measure_end(t, game, path, leads, first_claim):
    s = game.state
    winner = game.winner
    t.add("turns", value=int(s.ply) + 1)
    t.add("unfinished", value=winner is None)
    if winner is None:
        return
    held = [int(s.claimed[f] == winner) for f in range(e.N_FLAGS)]
    three = any(all(held[f : f + 3]) for f in range(7))
    five = sum(held) >= 5
    for name, value in (("three", three and not five), ("five", five and not three),
                        ("both", three and five)):  # fmt: skip
        t.add("ending", name, value=value)
    if first_claim is not None:
        t.add("first_claim_wins", value=first_claim == winner)

    # Turning a game around
    mine = np.array(path if winner == 0 else [1 - c for c in path])
    lead = np.array(leads if winner == 0 else [-n for n in leads])
    for low in (10, 25, 50):
        t.add("comeback", low, value=mine.min() < low / 100)
    for behind in (1, 2, 3):
        for player in (winner, 1 - winner):
            if (lead if player == winner else -lead).min() <= -behind:
                t.add("behind_wins", behind, value=player == winner)
    for turns in (5, 10, 15, 20):  # turns each
        if 2 * turns < len(mine):
            t.add("favorite_wins", turns, value=mine[2 * turns] > 0.5)

    for f in range(e.N_FLAGS):
        owner = s.claimed[f]
        size, fog = e.slots(s, f), s.fog[f] != e.NOBODY
        made = {}
        for p in range(2):
            cards = s.side[p, f, : s.side_n[p, f]].tolist()
            if len(cards) < size:
                continue
            made[p] = strength(cards, size, bool(fog))
            if fog:
                continue
            category, total = made[p] // 64, made[p] % 64
            name = CATEGORY_NAMES[category]
            for other in CATEGORY_NAMES[1:]:
                t.add("formation_made", other, value=other == name)
            if owner != e.NOBODY:
                t.add("formation_wins", name, value=owner == p)
                if size == 3 and category >= PHALANX:
                    highest = total // 3 + (category == WEDGE)
                    t.add("formation_highest", name, highest, value=owner == p)
            if ALEXANDER in cards or DARIUS in cards:
                t.add("leader_in_wedge", value=category == WEDGE)
        if owner != e.NOBODY:
            if len(made) < 2:
                how = "early"
            elif made[0] == made[1]:
                how = "tie"
            else:
                how = "total" if fog or made[0] // 64 == made[1] // 64 else "kind"
            for other in ("early", "kind", "total", "tie"):
                t.add("decided", other, value=other == how)
            for card, where in ((FOG, s.fog), (MUD, s.mud)):
                if where[f] != e.NOBODY:
                    t.add("cover_wins", TACTICS[card - N_TROOPS], value=where[f] == owner)


# ── Opening hands and first moves ────────────────────────────────────────────

SUPPORT = ("neighbor", "near", "same", "alone")
DEALS_PER_JOB = 500
OPENING_DEALS = 48


def _support(card: int, hand: list[int]) -> str:
    """The best partner this card has in the hand."""
    others = [c for c in hand if c != card]
    gaps = [abs(c - card) for c in others if c // 10 == card // 10]
    if 1 in gaps:
        return "neighbor"
    if 2 in gaps:
        return "near"
    return "same" if any(c % 10 == card % 10 for c in others) else "alone"


def hands(seed: int) -> list[tuple]:
    """Both players' chances and what their hands contain, and who won when the network, which
    is quick because it does not look ahead, played the game out. For many deals."""
    rng = np.random.default_rng([7, seed])
    states = [Game(order=rng.permutation(N_CARDS).tolist()).state for _ in range(DEALS_PER_JOB)]
    chance = chances(states, 0)
    out = []
    for s, c in zip(states, chance, strict=True):
        won = played_out(s, 0, rng.random((1, N_CARDS)))
        for p in range(2):
            hand = np.flatnonzero(s.hand[p]).tolist()
            values = np.bincount([x % 10 for x in hand], minlength=10)
            wedge = any({x + 1, x + 2} <= set(hand) and x % 10 < 8 for x in hand)
            out.append((float(c if p == 0 else 1 - c), p, wedge, int(values.max()) >= 3,
                        sum(x % 10 + 1 for x in hand), won))  # fmt: skip
    return out


def opening(seed: int) -> dict:
    """Every first move for one random hand, played out to the end over the same imagined deals.

    The critic would be quicker, but is not exact enough for differences as small as these. Each
    move counts against the average move with this hand. Flags are the same seen from either end.
    """
    rng = np.random.default_rng([8, seed])
    s = Game(order=rng.permutation(N_CARDS).tolist()).state
    hand = np.flatnonzero(s.hand[0]).tolist()
    luck = rng.random((OPENING_DEALS, N_CARDS))
    side = int(rng.integers(2))
    won = np.array([
        [to_the_end()._results(s, c * e.N_FLAGS + (4 - d if side else 4 + d), luck).mean()
         for d in range(5)]
        for c in hand
    ])  # fmt: skip
    won -= won.mean()
    t = Tally()
    for card, row in zip(hand, won, strict=True):
        t.add("opening_value", card % 10 + 1, value=row.mean())
        t.add("opening_support", _support(card, hand), value=row.mean())
    for d in range(5):
        t.add("opening_flag", d, value=won[:, d].mean())
    return {"tally": dict(t.rows)}


# ── Adding up ────────────────────────────────────────────────────────────────


class Sums:
    """Averages over games, with errors that treat each game as one observation."""

    def __init__(self, parts: list[dict]):
        self.n = len(parts)
        keys = sorted({k for p in parts for k in p["tally"]})
        self.at = {k: i for i, k in enumerate(keys)}
        self.values = np.zeros((2, len(keys), self.n))
        for g, part in enumerate(parts):
            for k, row in part["tally"].items():
                self.values[:, self.at[k], g] = row

    def _parts(self, key):
        """An average, and how far each game pulls it away from the average of the others."""
        if key not in self.at:
            return 0.0, np.zeros(self.n)
        total, weight = self.values[:, self.at[key]]
        mean = total.sum() / weight.sum()
        return mean, (total - mean * weight) / weight.sum()

    def get(self, *key) -> dict:
        """``value`` and its standard ``error``, and over how many cases ``n``."""
        name = "/".join(map(str, key))
        return self._row(name, *self._parts(name))

    def _row(self, name, mean, pull) -> dict:
        n = round(self.values[1, self.at[name]].sum()) if name in self.at else 0
        error = float((pull**2).sum() ** 0.5)
        if error < 1e-9 and n:  # always or never so far, which is no proof
            error = 1.5 / n  # so that two errors make the usual "rule of three"
        return {"value": round(float(mean), 5), "error": round(error, 5), "n": n}

    def _corrected(self, name):
        """The critic's average over all draws, plus how much playing on differed from it."""
        judged, played, there = (
            self._parts(f"{how}/{name}") for how in ("critic", "played", "critic_there")
        )
        return judged[0] + played[0] - there[0], judged[1] + played[1] - there[1]

    def corrected(self, group: str, names) -> list[dict]:
        return [
            {"id": n} | self._row(f"critic/{group}/{n}", *self._corrected(f"{group}/{n}"))
            for n in names
        ]

    def list(self, group: str, names, **extra) -> list[dict]:
        return [{"id": n} | self.get(group, n) for n in names]

    def ranked(self, group: str, names) -> list[dict]:
        return rank(self.list(group, names), [self._parts(f"{group}/{n}") for n in names])


def clearly_better(a, b) -> bool:
    """Whether average ``a`` beats ``b`` by more than two standard errors of their difference."""
    return bool(a[0] - b[0] > 2 * ((a[1] - b[1]) ** 2).sum() ** 0.5)


def rank(rows: list[dict], parts: list[tuple]) -> list[dict]:
    """Best first. A rank is one more than how many are clearly better, so some share one.

    ``parts`` has the average behind each row and how far each game pulls it.
    """
    place, ranked = 1, []
    for i in sorted(range(len(rows)), key=lambda i: -parts[i][0]):
        place = max(place, 1 + sum(clearly_better(other, parts[i]) for other in parts))
        ranked.append(rows[i] | {"rank": place})
    return ranked


def by_result(parts: list[dict], deck: int, names) -> dict:
    """What drawing each card of a deck was worth next to the deck's average card, by results.

    Every card still in the deck was equally likely to come. So each draw compares the card that
    came with the others that could have, and least squares puts these comparisons together.
    """
    rows = [(g, d) for g, part in enumerate(parts) for d in part["drawn"] if d["deck"] == deck]
    game = np.array([g for g, _ in rows])
    came = np.eye(len(names))[[d["kind"] for _, d in rows]]
    left = np.array([d["left"] for _, d in rows], float)
    won, surprise = (np.array([d[k] for _, d in rows]) for k in ("won", "surprise"))

    def pulls(per_draw):
        total = np.zeros((len(parts), len(names)))
        np.add.at(total, game, per_draw)
        return total

    against = came - left / left.sum(1, keepdims=True)
    # Only differences between cards can be told, so one direction is zero but for rounding.
    inverse = np.linalg.pinv(against.T @ against, rcond=1e-9, hermitian=True)
    solve = (np.eye(len(names)) - 1 / len(names)) @ inverse
    worth = solve @ against.T @ surprise
    pull = pulls(against * (surprise - against @ worth)[:, None]) @ solve.T

    n = came.sum(0)
    share = came.T @ won / n
    share_pull = pulls(came * (won[:, None] - share)) / n

    def row(value, pull, n):
        error = float((pull**2).sum() ** 0.5)
        return {"value": round(float(value), 5), "error": round(error, 5), "n": int(n)}

    found = [(worth[i], pull[:, i]) for i in range(len(names))]
    cards = [
        {"id": name} | row(*found[i], n[i]) | {"won": row(share[i], share_pull[:, i], n[i])}
        for i, name in enumerate(names)
    ]
    apart = sum(clearly_better(a, b) for a in found for b in found)
    return {"cards": rank(cards, found), "clear_pairs": apart}


def plain(values) -> dict:
    values = np.asarray(values, float)
    return {
        "value": round(float(values.mean()), 5),
        "error": round(float(values.std(ddof=1) / len(values) ** 0.5), 5),
        "n": len(values),
    }


def summarize(parts: list[dict], deals: list[tuple], openings: list[dict]) -> dict:
    s, o = Sums(parts), Sums(openings)
    values, kinds = range(1, 11), CATEGORY_NAMES[:0:-1]
    tactics = by_result(parts, 1, TACTICS)
    won = np.array([p["won"] for p in parts])
    luck = np.array([p["luck"] for p in parts])
    start = np.array([p["start"] for p in parts])

    # The luck of the draw averages zero whatever the critic thinks, so taking it off each result
    # leaves the first player's advantage as it was and most of the noise gone.
    average = plain([d[0] for d in deals if d[1] == 0])
    deal = start - average["value"]
    first = plain(won - luck - deal)
    first["error"] = round(float(np.hypot(first["error"], average["error"])), 5)

    chance = np.array([d[0] for d in deals])
    usual = np.where([d[1] == 0 for d in deals], average["value"], 1 - average["value"])
    edge = chance - usual  # going first aside
    order = np.sort(edge)
    tenth = len(order) // 10
    totals = np.array([d[4] for d in deals])
    marks = {
        "wedge": np.array([d[2] for d in deals]),
        "three": np.array([d[3] for d in deals]),
        "high": totals >= np.quantile(totals, 0.8),
        "low": totals <= np.quantile(totals, 0.2),
    }
    total_luck = luck + deal
    clear = won != 0.5

    return {
        "tactics": tactics["cards"],
        "tactics_clear_pairs": tactics["clear_pairs"],
        "leader_in_wedge": s.get("leader_in_wedge"),
        "cover_wins": s.list("cover_wins", ("fog", "mud")),
        "troops": by_result(parts, 0, values)["cards"],
        "decks": {
            "took": s.get("took_tactic/all"),
            "took_by_turn": s.list("took_tactic/turn", range(1, 21)),
            "has_drawn_by_turn": [
                row | {"cards": s.get("tactics_drawn", row["id"])["value"]}
                for row in s.list("has_drawn_tactic", range(1, LAST_TURN + 1))
            ],
            "took_by_held": s.list("took_tactic/held", range(4)),
            "gap": s.corrected("deck", ["all"])[0],
            "gap_by_stage": s.corrected("deck_stage", range(4)),
        },
        "formations": [
            {"id": k, "made": s.get("formation_made", k), "wins": s.get("formation_wins", k)}
            for k in kinds
        ],
        "wedges": s.list("formation_highest/Wedge", range(3, 11)),
        "phalanxes": s.list("formation_highest/Phalanx", values),
        "decided": s.list("decided", ("early", "kind", "total", "tie")),
        "flags": s.ranked("flag_played", range(5)),
        "early_flags": s.list("early_flag", range(5)),
        "first_player": plain([d[5] for d in deals if d[1] == 0]),
        "first_player_general": first,
        "luck": {
            "luckier_won": plain((won == (total_luck > 0))[clear]),
            "slope": round(float(np.polyfit(total_luck, won, 1)[0]), 3),
            "share": round(float(np.corrcoef(total_luck, won)[0, 1] ** 2), 3),
        },
        "ending": s.list("ending", ("three", "five", "both")),
        "unfinished": s.get("unfinished"),
        "turns": s.get("turns"),
        "turns_spread": np.quantile(s.values[0, s.at["turns"]], (0.1, 0.5, 0.9)).tolist(),
        "first_claim_wins": s.get("first_claim_wins"),
        "comeback": s.list("comeback", (10, 25, 50)),
        "behind_wins": s.list("behind_wins", (1, 2, 3)),
        "favorite_wins": s.list("favorite_wins", (5, 10, 15, 20)),
        "hands": {
            "best_tenth": plain(0.5 + order[-tenth:]),
            "worst_tenth": plain(0.5 + order[:tenth]),
            "marks": [
                {"id": k} | plain(edge[m]) | {"share": round(float(m.mean()), 4)}
                for k, m in marks.items()
            ],
        },
        "opening": {
            "value": o.ranked("opening_value", values),
            "support": o.ranked("opening_support", SUPPORT),
            "flag": o.ranked("opening_flag", range(5)),
        },
        # The critic by itself, to see how far playing on moved it
        "critic": {
            "gap": s.get("critic/deck/all"),
            "flags": s.list("flag_worth", range(5)),
        },
    }


def report(parts: list[dict], deals: list[tuple], openings: list[dict]) -> dict:
    """Everything the page shows, and where it came from."""
    summary = summarize(parts, deals, openings)
    source = {
        "bot": bot_id(),
        "level": "general",
        "candidates": CANDIDATES,
        "games": len(parts),
        "draws": summary["decks"]["took"]["n"],
        "deals": len(deals) // 2,
        "openings": len(openings),
        "date": date.today().isoformat(),
    }
    return {"source": source} | summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=800)
    parser.add_argument("--openings", type=int, default=900, help="hands to try first moves with")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if ai.analyst().value is None:
        parser.error("this needs value.npz")

    played = games(args.games, args.workers)
    parts = list(spread(measure, played, args.workers, "measured"))
    deals = [d for part in spread(hands, range(40), args.workers, "dealt") for d in part]
    openings = list(spread(opening, range(args.openings), args.workers, "opened"))
    args.out.write_text(json.dumps(report(parts, deals, openings), indent=1) + "\n")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
