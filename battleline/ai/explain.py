"""Why is one move better than another? Facts that separate two moves, without any guessing.

Everything said comes from one of three places:

* ``survey`` works from the rules: what is settled at each Flag, what could be claimed next turn,
  and with which cards. It knows what the player who moved could see and no more.
* ``_play_out`` counts: both moves are played on to the end of the game in the same imagined deals.
  The network plays both sides, and not always well, so only large differences are mentioned, only
  at Flags that the moves have to do with, and only after what the rules say.
* ``endgame.count``, close to the end, tries every hand the opponent could have.

A fact is a small dictionary, which the client puts into words. Most important first, two at most.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np

from .. import engine as e
from .._jit import njit
from ..cards import DARIUS, FOG, N_CARDS, N_TROOPS, code
from ..formations import best_strength, describe
from . import features as ft
from .endgame import Count
from .rollout import play_one, workspace
from .search import determinize

MOST = 2  # facts for one move
FEW = 3  # cards worth listing by name
NOTABLE = 0.15  # by how much the opponent's chance of a claim must differ to be mentioned
DEALS = 200  # imagined games played to the end for each of two moves
TO_THE_END = 400  # decisions; more than any game has
CLEAR, SURE = 0.15, 3.5  # the least difference to mention, and in standard errors
HELPS = 0.03  # a Flag must be won this much more often for a fact about it to be the reason


@njit(cache=True)
def _claims_after(s, table, player, card, flag, found):
    """Which Flags could ``player`` prove right after playing ``card`` at ``flag``?"""
    table[0] = s
    t = table[0]
    t.turn, t.phase = player, e.PLAY
    if not t.hand[player, card]:
        t.hand[player, card] = 1
        t.hand_n[player] += 1
    if card < N_TROOPS:
        e.apply(t, card * e.N_FLAGS + flag)
    else:
        e.apply(t, e.A_TACTIC + (card - N_TROOPS) * e.N_FLAGS + flag)
    return e.claimable(t, player, found)


@njit(cache=True)
def _with(side, n, card, size, fog, none, zero):
    """Strength of ``side`` once ``card`` completes it."""
    cards = np.empty(e.MAX_SLOTS + 1, np.int8)
    for i in range(n):
        cards[i] = side[i]
    cards[n] = card
    return best_strength(cards, n + 1, size, fog, none, zero)


@njit(cache=True)
def _survey(s, me, table, safe, lost, mine, theirs, beats, ready, exposed):
    """Fill in, for each Flag still open, what ``me`` can tell about it. See ``Survey``."""
    opp = 1 - me
    colors, counts = np.empty((3, 6), np.int64), np.empty((3, 10), np.int64)
    none, zero = np.zeros(6, np.int64), np.zeros(10, np.int64)
    found = np.empty(e.N_FLAGS, np.int8)
    unseen = np.empty(N_TROOPS, np.int8)
    ft.fill_pools(s, me, colors, counts)
    e.unseen_troops(s, unseen)
    tactics = e.may_play_tactics(s, me)
    for f in range(e.N_FLAGS):
        if s.claimed[f] != e.NOBODY:
            continue
        size, fog = e.slots(s, f), s.fog[f] != e.NOBODY
        n, m = s.side_n[me, f], s.side_n[opp, f]
        mine[f] = best_strength(s.side[me, f], n, size, fog, colors[ft.OPEN], counts[ft.OPEN])
        theirs[f] = best_strength(
            s.side[opp, f], m, size, fog, colors[ft.UNSEEN], counts[ft.UNSEEN]
        )
        tie = s.last_card[f] == opp
        if n >= size:
            safe[f] = mine[f] > theirs[f] or (mine[f] == theirs[f] and (m < size or tie))
        if m >= size:
            lost[f] = theirs[f] > mine[f] or (mine[f] == theirs[f] and (n < size or not tie))
        if n >= size and m == size - 1:
            for c in range(N_TROOPS):
                if unseen[c]:
                    beats[f, c] = _with(s.side[opp, f], m, c, size, fog, none, zero) > mine[f]
        if n < size:
            for c in range(FOG):
                if not s.hand[me, c] or (c >= N_TROOPS and not tactics):
                    continue
                if N_TROOPS <= c <= DARIUS and s.leader_played[me]:
                    continue
                if _claims_after(s, table, me, c, f, found):
                    for g in range(e.N_FLAGS):
                        ready[g, c] |= found[g]
        if m == size - 1:
            for c in range(N_TROOPS):
                if unseen[c] and not s.hand[me, c]:
                    _claims_after(s, table, opp, c, f, found)
                    exposed[f, c] = found[f]


@dataclass(frozen=True)
class Survey:
    """The table after a move, as its player sees it. The first index is always the Flag."""

    safe: np.ndarray  # my side is complete and no Troop card I can't see beats it
    lost: np.ndarray  # their side is complete and no Troop card left beats it for me
    mine: np.ndarray  # the best strength I can still reach with Troops
    theirs: np.ndarray  # the best they can still reach, as far as I can tell
    beats: np.ndarray  # [flag, card] the last card of theirs that would beat my finished side
    ready: np.ndarray  # [flag, card] playing this from my hand next turn proves the Flag
    exposed: np.ndarray  # [flag, card] the opponent could play this next turn and claim


def survey(s, me: int) -> Survey:
    out = Survey(
        np.zeros(e.N_FLAGS, np.bool_), np.zeros(e.N_FLAGS, np.bool_),
        np.full(e.N_FLAGS, -1), np.full(e.N_FLAGS, -1),
        np.zeros((e.N_FLAGS, N_TROOPS), np.bool_),
        np.zeros((e.N_FLAGS, N_CARDS), np.int8), np.zeros((e.N_FLAGS, N_TROOPS), np.int8),
    )  # fmt: skip
    _survey(s, me, e.new_states(1), *vars(out).values())
    return out


def held_chance(s, me: int, cards: np.ndarray) -> float:
    """How likely the opponent is to hold one of these Troops, if every deal is as likely."""
    opp, known = 1 - me, int(s.known_top[me, 0])
    n = int(s.deck_n[0])
    hidden = set(s.deck[0, : n - known].tolist()) | set(np.flatnonzero(s.hand[opp, :N_TROOPS]))
    hits, size = len(hidden & set(cards.tolist())), int(s.hand[opp, :N_TROOPS].sum())
    return 1 - comb(len(hidden) - hits, size) / comb(len(hidden), size)


@njit(cache=True, nogil=True)
def _play_out(net, root, action, luck, state, room, claimed):
    """Play ``action`` and then the whole game, once per row of ``luck``."""
    for w in range(len(luck)):
        state[0] = root
        s = state[0]
        determinize(s, root.turn, luck[w])
        e.apply(s, action)
        ft.auto_claim(s)
        play_one(net, state, 0, TO_THE_END, room)
        for f in range(e.N_FLAGS):
            claimed[w, f] = s.claimed[f]


def play_out(net, state, action: int, luck: np.ndarray) -> np.ndarray:
    """Who holds each Flag at the end of each game: ``[deal, flag]``."""
    claimed = np.empty((len(luck), e.N_FLAGS), np.int8)
    _play_out(net, state, int(action), luck, e.new_states(1), workspace(), claimed)
    return claimed


def _round(share) -> float:
    return round(float(share), 3)


def _names(cards: np.ndarray) -> list[str]:
    return [code(c) for c in cards]


def _outcome(before, action: int, after, me: int) -> dict | None:
    """What the move settled on the spot, where its description doesn't say it all."""
    if after.phase == e.OVER and after.winner == me:
        return {"kind": "wins", "how": "five" if (after.claimed == me).sum() >= 5 else "row"}
    if action < e.A_TACTIC:
        won = np.flatnonzero((after.claimed == me) & (before.claimed != me))
        for f in won[won != action % e.N_FLAGS]:
            card = code(action // e.N_FLAGS)
            return {"kind": "proves", "flag": int(f), "card": card}
    return None


def _gained(ready: np.ndarray, instead: np.ndarray) -> np.ndarray:
    """Cards that can prove a Flag next turn, if the other move leaves none, or only Tactics."""
    troops = np.flatnonzero(ready[:N_TROOPS])
    if len(troops):
        return troops if not instead[:N_TROOPS].any() else troops[:0]
    return np.flatnonzero(ready) if not instead.any() else troops


def counted(count: Count, other: Count | None) -> list[dict]:
    """Against how many of their possible hands I win next turn, and how many win for them."""
    facts = []
    if count.wins:
        facts.append(
            {"kind": "forced", "hands": count.wins, "of": count.hands, "plan": list(count.plan)}
        )
    danger, instead = (1 - c.most if c else 0.0 for c in (count, other))
    if danger - instead >= NOTABLE or danger == 1:
        facts.append({"kind": "danger", "hands": count.loses, "of": count.hands})
    return facts


@dataclass(frozen=True)
class Move:
    action: int
    after: np.void  # the table once it is made
    loss: float
    seen: Survey  # of that table


def compare(before, was: Survey, x: Move, y: Move, counts: list | None = None) -> list[dict]:
    """What tells ``x`` from ``y``, two moves in ``before``, of which ``was`` is the survey.

    ``counts`` holds who won each Flag when ``x`` and ``y`` were played out in the same deals.
    """
    me = int(before.turn)
    action, after, other = x.action, x.after, y.after
    settled = _outcome(before, action, after, me)
    if settled and settled["kind"] == "wins":
        return [settled]
    good, bad = [settled] if settled else [], []
    a, b = x.seen, y.seen
    for f in np.flatnonzero(after.claimed == e.NOBODY).tolist():
        flag = {"flag": f}
        finished = after.side_n[me, f] >= e.slots(after, f)
        formation = {"formation": describe(int(a.mine[f]))[0] if after.fog[f] < 0 else "Total"}
        if a.safe[f] and not b.safe[f] and other.claimed[f] != me:
            held = np.flatnonzero(a.beats[f])
            held = _names(held) if len(held) <= FEW else []
            good.append({"kind": "safe", **flag, **formation, "held": held})
        elif was.lost[f] and not a.lost[f] and b.lost[f]:
            good.append({"kind": "reopens", **flag})
        elif a.lost[f] and not b.lost[f]:
            bad.append({"kind": "gives_up", **flag})
        elif other.claimed[f] == e.NOBODY and (cards := _gained(a.ready[f], b.ready[f])).size:
            fact = {"kind": "prepares", **flag, "cards": _names(cards) if len(cards) <= FEW else []}
            if action < e.A_TACTIC and action % e.N_FLAGS != f and not was.ready[f, cards].any():
                fact["card"] = code(action // e.N_FLAGS)  # seeing it there is what proves the Flag
            good.append(fact)
        elif finished and other.side_n[me, f] < e.slots(other, f):
            beaters = np.flatnonzero(a.beats[f] & (after.hand[me, :N_TROOPS] == 0))
            if 0 < len(beaters) <= FEW:
                chance = held_chance(after, me, beaters)
                fact = {"kind": "beatable", **flag, **formation, "cards": _names(beaters)}
                (good if chance < 0.5 else bad).append(fact | {"chance": _round(chance)})
        if other.claimed[f] == e.NOBODY:
            risk = held_chance(after, me, np.flatnonzero(a.exposed[f]))
            instead = held_chance(other, me, np.flatnonzero(b.exposed[f]))
            if abs(risk - instead) >= NOTABLE:
                fact = {"kind": "exposed", **flag}
                fact |= {"chance": _round(risk), "instead": _round(instead)}
                (good if risk < instead else bad).append(fact)
            best, instead = (describe(max(0, int(q.theirs[f])))[0] for q in (a, b))
            taken = after.side_n[1 - me, f] != before.side_n[1 - me, f]
            said = any(fact["flag"] == f for fact in good)
            if taken and not said and 0 <= a.theirs[f] // 64 < b.theirs[f] // 64:
                good.append({"kind": "weakens", **flag, "best": best, "was": instead})

    better = x.loss <= y.loss
    if counts is None:
        return (good if better else bad + good)[:MOST]
    won, instead = ((c == me).astype(float) for c in counts)
    gave, given = ((c == 1 - me).astype(float) for c in counts)
    sign = 1 if better else -1
    gap, lost = sign * (won - instead), sign * (gave - given)
    # A fact about a Flag is only the reason if that Flag then does better, or worse. That a
    # finished formation can still be beaten is worth knowing either way.
    gain = (gap - lost).mean(axis=0)
    facts = [
        fact for fact in (good if better else bad)
        if fact["kind"] in ("proves", "beatable") or gain[fact["flag"]] >= HELPS
    ][:MOST]  # fmt: skip
    # Counts at a Flag that neither move touched are mostly the network's own later mistakes.
    about = (after.side_n != other.side_n).any(axis=0) | (after.claimed != other.claimed)
    about[[fact["flag"] for fact in facts]] = True
    size, error = gap.mean(axis=0), gap.std(axis=0) / len(gap) ** 0.5
    size[~about | (gain <= 0) | (size < np.maximum(CLEAR, SURE * error))] = 0
    if len(facts) < MOST and size.any():
        f = int(np.argmax(size))
        share = {"chance": won[:, f].mean(), "instead": instead[:, f].mean()}
        facts.append({"kind": "wins_flag", "flag": f, **{k: _round(v) for k, v in share.items()}})
    return facts


__all__ = ["DEALS", "Move", "Survey", "compare", "counted", "held_chance", "play_out", "survey"]
