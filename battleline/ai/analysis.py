"""How good was that move, and how lucky was that card? Chances of winning, a grade for every
decision, and what each draw was worth.

Three questions are kept apart:

* ``chance``: who is winning, with both hands face up? Only the order of the decks is unknown, and
  the player to move begins with the strongest action found, if one is given.
* ``judge``: how much did a move give away, going by what its player could see? The hidden cards
  are imagined afresh many times, as in ``search.py``, so nobody is blamed for bad luck.
* ``luck``: how much better was the card drawn than the average card that could have come?
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import engine as e
from .._jit import njit
from ..cards import N_CARDS, N_TROOPS
from ..game import describe_action
from . import endgame, explain
from . import features as ft
from .net import Observation, PolicyNet
from .rollout import pack, play_one, workspace
from .search import DEPTH, UNDECIDED, ValueNet, determinize, outcome

# The least a move must give away, in chance of winning, to earn each grade.
GRADES = ((0.10, "blunder"), (0.05, "mistake"), (0.02, "loose"), (0.01, "fine"), (0.005, "good"))
BEST = "best"
ONLY = 0.10  # what every other action must give away for one to be the only move

EXPLAIN = 0.05  # when this much hangs on a choice, it is played out to explain it

CANDIDATES = 8  # alternatives considered, the network's favourites
# Candidates are tried in this many imagined deals a round, for so many rounds. Those two standard
# errors behind the leader drop out, so that only close decisions take long.
SCREEN, ROUNDS = (32, 4) if DEPTH else (12, 2)
# The best and the move played are then compared, this many deals at a time.
COMPARE, AT_MOST = (100, 800) if DEPTH else (24, 96)
PRECISE = 0.004  # a standard error that tells half a percent from nothing
OPEN_HANDS = 200 if DEPTH else 12  # imagined deals to judge a position with both hands known
LUCK_DEALS = 200  # imagined deals to check what a card was worth
FIRST_PLAYER = 0.475  # what the critic gives whoever begins, on average over 20,000 deals
# The network's own preference only breaks near ties: this much chance of winning per unit of logit,
# up to a limit. It is so sure of drawing Troops that without one no Tactics card could be better.
PREFERENCE, UNITS = 0.005, 3.0


@njit(cache=True)
def shuffle_decks(s, luck):
    """Reorder, in place, the part of each deck that neither player has seen.

    The cards are put in order first, so that the result depends on ``luck`` (one number in [0, 1)
    per card) and on which cards are left, and never on the real order.
    """
    for d in range(2):
        first = 0 if d == 0 else N_TROOPS
        n = s.deck_n[d] - max(s.known_top[0, d], s.known_top[1, d])
        if n < 2:
            continue
        s.deck[d, :n] = np.sort(s.deck[d, :n])
        for i in range(n - 1, 0, -1):
            j = int(luck[first + i] * (i + 1))
            a, b = s.deck[d, i], s.deck[d, j]
            s.deck[d, i], s.deck[d, j] = b, a


@njit(cache=True)
def _put_on_top(s, d, card):
    """Let ``card`` change places with the top card of deck ``d``, in which it is."""
    top = s.deck_n[d] - 1
    for i in range(top):
        if s.deck[d, i] == card:
            s.deck[d, i] = s.deck[d, top]
    s.deck[d, top] = card


@njit(cache=True, nogil=True)
def _imagine(net, depth, root, face_up, top, action, luck, state, room, g, flags, result, mover):
    """Play ``action`` (-1 for none) in one imagined game per row of ``luck``.

    If ``action`` is a draw, ``top`` is the card it finds; -1 leaves that to chance.

    Fills in the result for the player to move at ``root``, or UNDECIDED together with both
    players' views, the one to move first, for the critic.
    """
    me = root.turn
    for w in range(len(luck)):
        state[0] = root
        s = state[0]
        if face_up:
            shuffle_decks(s, luck[w])
        else:
            determinize(s, me, luck[w])
        if top >= 0:
            _put_on_top(s, action - e.A_DECK, top)
        if action >= 0:
            e.apply(s, action)
        ft.auto_claim(s)
        if depth:
            play_one(net, state, 0, depth, room)
        mover[w] = s.turn
        result[w] = UNDECIDED
        if s.phase == e.OVER:
            result[w] = outcome(s, me)
            continue
        for p in range(2):
            ft.observe(s, s.turn if p == 0 else 1 - s.turn, g[p, w], flags[p, w])


def _grade(loss: float) -> str:
    return next((name for least, name in GRADES if loss >= least), BEST)


def _copy(state):
    s = e.new_states(1)
    s[0] = state
    return s[0]


@njit(cache=True, nogil=True)
def _draw_each(root, action, cards, state, g, flags, result, mover):
    """Take the draw ``action`` once for each of ``cards``, as if that card lay on top."""
    me, d = root.turn, action - e.A_DECK
    for k in range(len(cards)):
        state[0] = root
        s = state[0]
        _put_on_top(s, d, cards[k])
        e.apply(s, action)
        ft.auto_claim(s)
        mover[k] = s.turn
        result[k] = UNDECIDED
        if s.phase == e.OVER:
            result[k] = outcome(s, me)
            continue
        for p in range(2):
            ft.observe(s, s.turn if p == 0 else 1 - s.turn, g[p, k], flags[p, k])


@dataclass(frozen=True)
class Option:
    steps: list[dict]  # described: a card, where it goes if it is lifted first, any Flags won
    loss: float
    played: bool
    why: list[dict] = field(default_factory=list)  # what sets it apart: see ``explain.compare``


@dataclass(frozen=True)
class Verdict:
    grade: str
    loss: float  # chance of winning given away, 0 to 1; 0 for the best grade
    better: list[dict]  # what would have been stronger, as described actions; empty if nothing
    best: int  # that action's number; -1 if claiming was all there was to do
    chance: float | None = None  # of winning after the best action, by what the player could see
    options: tuple[Option, ...] = ()  # the strongest first, with the action played among them

    certain: bool = False  # the best action wins next turn, whatever the opponent holds

    @property
    def only(self) -> bool:
        """Whether this was the best action and all others tried gave away a lot."""
        others = [o.loss for o in self.options if not o.played]
        return self.grade == BEST and bool(others) and min(others) >= ONLY


class Analyst:
    """Safe to share between threads."""

    def __init__(self, policy: PolicyNet, value: ValueNet, *, depth: int = DEPTH):
        self.policy, self.value, self.net, self.depth = policy, value, pack(policy.w), depth
        self.pause = lambda: None  # called before every batch of imagined games, and may wait

    def _results(self, state, action, luck, *, face_up=False, top=-1):
        """Chance of winning for the player to move, in each imagined deal."""
        self.pause()
        n, me = len(luck), state.turn
        g = np.zeros((2, n, ft.N_GLOBAL), np.float32)
        flags = np.zeros((2, n, e.N_FLAGS, ft.N_FLAG), np.float32)
        result, mover = np.empty(n), np.empty(n, np.int64)
        _imagine(
            self.net, self.depth, state, face_up, top, int(action), luck,
            e.new_states(1), workspace(), g, flags, result, mover,
        )  # fmt: skip
        judged = np.where(mover == me, 1.0, -1.0) * self.value(g, flags)
        return 0.5 + 0.5 * np.where(result == UNDECIDED, judged, result)

    def chance(self, state, player: int, seed: int = 0, first: int = -1) -> float:
        """How likely ``player`` is to win from here, with both hands known.

        ``first`` is the action to begin with: ``judge`` knows a good one. By default it is the
        network's favourite, and where that is poor the position looks worse than it is.
        """
        if state.phase == e.OVER:
            return 0.5 + 0.5 * outcome(state, player)
        luck = np.random.default_rng(seed).random((OPEN_HANDS, N_CARDS))
        mine = float(self._results(state, first, luck, face_up=True).mean())
        return mine if state.turn == player else 1 - mine

    def luck(self, state, action: int) -> float | None:
        """What the card drawn by ``action`` was worth to its player, in chance of winning.

        Zero is the average over every card that could have come, so luck evens out in the long
        run. Both hands are known. None if this is no draw.

        The critic judges every case, which is exact but shallow: it can miss that a card wins the
        game. So the draw is also played on, with this card and with one left to chance, and the
        critic is only believed as far as the result of that allows.
        """
        if not e.A_DECK <= action < e.A_RETURN:
            return None
        d = action - e.A_DECK
        if state.known_top[:, d].max() > 0:
            return 0.0  # somebody put this card here with Scout
        cards = state.deck[d, : state.deck_n[d]].astype(np.int64)
        n = len(cards)
        g = np.zeros((2, n, ft.N_GLOBAL), np.float32)
        flags = np.zeros((2, n, e.N_FLAGS, ft.N_FLAG), np.float32)
        result, mover = np.empty(n), np.empty(n, np.int64)
        _draw_each(state, int(action), cards, e.new_states(1), g, flags, result, mover)
        judged = np.where(mover == state.turn, 1.0, -1.0) * self.value(g, flags)
        chances = 0.5 + 0.5 * np.where(result == UNDECIDED, judged, result)
        worth = float(chances[-1] - chances.mean())
        if not self.depth or n == 1:
            return worth
        deals = np.random.default_rng(int(state.ply)).random((LUCK_DEALS, N_CARDS))
        this = self._results(state, action, deals, face_up=True, top=int(cards[-1]))
        gap = this - self._results(state, action, deals, face_up=True)
        middle, error = float(gap.mean()), float(gap.std()) / LUCK_DEALS**0.5
        return min(max(worth, middle - 2 * error), middle + 2 * error)

    def deal_luck(self, state) -> float:
        """How much the opening hands favor the player to move, next to an average deal."""
        g = np.zeros((2, 1, ft.N_GLOBAL), np.float32)
        flags = np.zeros((2, 1, e.N_FLAGS, ft.N_FLAG), np.float32)
        for p in range(2):
            ft.observe(state, state.turn if p == 0 else 1 - state.turn, g[p, 0], flags[p, 0])
        return float(0.5 + 0.5 * self.value(g, flags)[0]) - FIRST_PLAYER

    def judge(self, state, action: int, seed: int = 0) -> Verdict | None:
        """Grade ``action``. None if there was nothing to decide."""
        if e.A_CLAIM <= action < e.A_END:
            return None
        rng = np.random.default_rng(seed)
        claimed = _copy(state)
        ft.auto_claim(claimed)  # the alternative always claims first
        claims = [
            {"kind": "claim", "flag": f}
            for f in range(e.N_FLAGS)
            if claimed.claimed[f] != state.claimed[f]
        ]
        best = -1  # claiming can end the turn, or the game
        if claimed.phase != e.OVER and claimed.turn == state.turn:
            o = Observation().update(claimed)
            if len(o.ids) < 2 and not claims:
                return None
            logits = self.policy.logits(o.globals, o.flags, o.act, o.act_flag, o.act_card)
            top = np.argsort(-logits, kind="stable")[:CANDIDATES]
            lead, behind, chance = self._pick(claimed, o.ids, logits, top, rng)
            best = int(o.ids[top[lead]])
            losses = dict(zip(o.ids[top].tolist(), behind.tolist(), strict=True))
            if best == action and not claims:
                luck = rng.random((2 * COMPARE, N_CARDS))
                chance = float(self._results(claimed, best, luck).mean())
                return self._verdict(claimed, losses, action, chance, rng)

        # Compare on new deals: the ones used for choosing flatter whatever was chosen.
        # They also give a fair idea of the chance itself.
        gaps, level = np.empty(0), np.empty(0)
        while len(gaps) < AT_MOST:
            luck = rng.random((COMPARE, N_CARDS))
            won = self._results(claimed if best >= 0 else state, best, luck)
            level = np.append(level, won)
            gaps = np.append(gaps, won - self._results(state, action, luck))
            loss, error = float(gaps.mean()), gaps.std() / len(gaps) ** 0.5
            if error <= max(PRECISE, loss / 10) or loss + 2 * error < GRADES[-1][0]:
                break  # known well enough, or surely nothing
        if loss < max(error, GRADES[-1][0]):  # too little to be sure of
            loss = 0.0
        if claims or best < 0:  # not a choice between actions
            better = claims + self._line(claimed, best)[0] if loss else []
            return Verdict(_grade(loss), loss, better, best)
        return self._verdict(claimed, losses | {action: loss}, action, float(level.mean()), rng)

    def _verdict(self, state, losses: dict[int, float], action: int, chance: float, rng) -> Verdict:
        """The verdict on ``action``, given the estimates. Near the end, some are replaced."""
        counts = self._counts(state, losses)
        if counts:
            # A count over every possible hand beats an estimate wherever the two disagree.
            chances = {a: chance - loss for a, loss in losses.items()}
            for a, c in counts.items():
                chances[a] = min(max(chances.get(a, 0.0), c.least), c.most)
            chance = max(chances.values())
            losses = {a: chance - c for a, c in chances.items()}
            if losses[action] < GRADES[-1][0]:
                losses[action] = 0.0
        best = min(losses, key=lambda a: (losses[a], a != action))
        loss = losses[action]
        better = self._line(state, best)[0] if loss else []
        options = self._options(state, losses, action, counts, rng)
        certain = best in counts and counts[best].certain
        return Verdict(_grade(loss), loss, better, best, chance, options, certain)

    def _counts(self, state, losses: dict[int, float]) -> dict[int, endgame.Count]:
        """What can be counted exactly after the actions tried, and after any other sure to win."""
        if state.phase not in (e.PLAY, e.REDEPLOY_TO, e.TRAITOR_TO):
            return {}  # a draw settles nothing on the table
        me = int(state.turn)
        counts = {a: endgame.count(self._line(state, a)[1], me) for a in losses}
        if not any(c and c.certain for c in counts.values()):
            sure = self.sure_win(state, Observation().update(state).ids.tolist())
            if sure is not None:
                counts[sure] = endgame.count(self._line(state, sure)[1], me)
        return {a: c for a, c in counts.items() if c}

    def sure_win(self, state, actions: list[int]) -> int | None:
        """One of ``actions`` that wins now or, failing that, next turn whatever the opponent has.

        Uses only what the player to move can see.
        """
        me, later = int(state.turn), None
        if state.phase not in (e.PLAY, e.REDEPLOY_TO, e.TRAITOR_TO) or not endgame.near(state, me):
            return None
        for a in actions:
            after = self._line(state, a)[1]
            if after.phase == e.OVER and after.winner == me:
                return a
            if later is None and (c := endgame.count(after, me)) and c.certain:
                later = a
        return later

    def _pick(self, state, ids, logits, tried, rng) -> tuple[int, np.ndarray, float]:
        """Which of ``tried`` is strongest, how far the others are behind, and its chance."""
        won = np.full((len(tried), ROUNDS * SCREEN), np.nan)
        prior = -PREFERENCE * np.minimum(logits[tried].max() - logits[tried], UNITS)
        close = np.arange(len(tried))
        for r in range(ROUNDS):
            luck = rng.random((SCREEN, N_CARDS))
            for i in close:
                won[i, r * SCREEN : (r + 1) * SCREEN] = self._results(state, ids[tried[i]], luck)
            seen = won[close, : (r + 1) * SCREEN]
            score = seen.mean(axis=1) + prior[close]
            lead = np.argmax(score)
            error = (seen[lead] - seen).std(axis=1) / seen.shape[1] ** 0.5
            best = close[lead]
            close = close[score[lead] - score <= 2 * np.maximum(error, 0.002)]
            if len(close) == 1:
                break
        # Each is compared with the best in the deals it was tried in.
        behind = np.maximum(np.nanmean(won[best] - won, axis=1), 0.0)
        return best, behind, float(np.nanmean(won[best]))

    def _options(self, state, losses, action: int, counts, rng) -> tuple[Option, ...]:
        """All that was tried, the strongest first, each explained next to its rival.

        The strongest is held against the action played, or else the runner-up, and all others
        against the strongest. If much hangs on that first pair, both are played out as well.
        """
        ranked = sorted(losses, key=lambda a: (losses[a], a != action))
        lines = {a: self._line(state, a) for a in ranked}
        best, *others = ranked
        # Draws leave the table as it was, so there is nothing to tell them apart by.
        if state.phase != e.PLAY or not others:
            return tuple(Option(lines[a][0], losses[a], a == action) for a in ranked)
        was = explain.survey(state, state.turn)
        moves = {}
        for a in ranked:
            after = lines[a][1]
            moves[a] = explain.Move(a, after, losses[a], explain.survey(after, state.turn))
        rival = action if action != best else others[0]
        ends = {}
        if self.depth and losses[rival] >= (EXPLAIN if rival == action else ONLY):
            luck = rng.random((explain.DEALS, N_CARDS))
            both = [explain.play_out(self.net, state, a, luck) for a in (best, rival)]
            ends = {best: both, rival: both[::-1]}
        options = []
        for a in ranked:
            other = rival if a == best else best
            why = explain.compare(state, was, moves[a], moves[other], ends.get(a))
            if a in counts and moves[a].after.phase != e.OVER:
                counted = explain.counted(counts[a], counts.get(other))
                why = counted if counts[a].certain else (counted + why)[: explain.MOST]
            options.append(Option(lines[a][0], losses[a], a == action, why))
        return tuple(options)

    def _line(self, state, action) -> tuple[list[dict], np.void]:
        """``action`` described, with where a lifted card would go and the Flags it wins.

        Also returns the table afterwards.
        """
        if action < 0:
            return [], state
        steps = [describe_action(state, action)]
        s = _copy(state)
        e.apply(s, action)
        if s.phase in (e.REDEPLOY_TO, e.TRAITOR_TO):
            o = Observation().update(s)
            logits = self.policy.logits(o.globals, o.flags, o.act, o.act_flag, o.act_card)
            move = int(o.ids[np.argmax(logits)])
            steps.append(describe_action(s, move))
            e.apply(s, move)
        if s.phase != e.OVER:
            ft.auto_claim(s)
        won = np.flatnonzero((s.claimed != state.claimed) & (s.claimed == state.turn))
        return steps + [{"kind": "claim", "flag": int(f)} for f in won], s
