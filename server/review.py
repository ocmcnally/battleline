"""Analyses a game in the background while it is played, so that little is left to do at the end.

Nobody is shown any of it before then: see ``finished_room`` in ``main.py``. What is still missing
when the game ends fills in while the players watch.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor

from battleline import Game
from battleline.ai.analysis import Analyst
from battleline.ai.bot import analyst

from . import config

log = logging.getLogger(__name__)

# Shared by all reviews: one waits for another, and bots keep some of the processor.
_pool = ThreadPoolExecutor(max(1, min(4, int(config.PROCESSORS) // 2)), "review")

# Analysis stands still while a bot is thinking, so that nobody waits longer for its move. It never
# waits longer than this for each batch of imagined games, however many bots there are.
STAND_STILL = 5.0
_undisturbed = threading.Event()
_undisturbed.set()
_thinking = 0


@contextlib.contextmanager
def bot_thinking():
    """Leave the processor to a bot. Only for use on the event loop's thread."""
    global _thinking
    _thinking += 1
    _undisturbed.clear()
    try:
        yield
    finally:
        _thinking -= 1
        if not _thinking:
            _undisturbed.set()


def _analyst() -> Analyst:
    found = analyst()
    found.pause = _give_way
    return found


def _give_way() -> None:
    _undisturbed.wait(STAND_STILL)


class Review:
    """Chances of winning before every turn and at the end, verdicts on every decision, and luck."""

    def __init__(self, game: Game):
        """Covers what has been played so far. Call ``follow`` when there is more."""
        self._played = game
        record = game.record()
        self._game = Game(first=record["first"], advanced=record["advanced"], order=record["order"])
        self._chances: list[Future] = []  # for seat 0
        self._moves: list[tuple[int, int, int, Future]] = []  # turn, event, player
        self._luck: list[tuple[int, int, int, Future]] = []  # the same, for draws
        self._events = 0  # how many have been dealt with
        self._by: int | None = None  # who made the last of them
        self._first = self._game.turn
        self._deal = self._submit(_analyst().deal_luck, self._game.state.copy())
        self.follow()

    def follow(self) -> None:
        """Take in everything that has happened since the last time."""
        game, actions, events = self._game, self._played.actions, self._played.events
        for i in range(self._events, len(events)):
            event, job = events[i], None
            if i < len(actions):  # a resignation or a lost clock is not a decision
                job = self._submit(_analyst().judge, game.state.copy(), actions[i], i)
            if event.player != self._by:
                self._by = event.player
                self._chances.append(self._chance(game, job))
            if job:
                self._moves.append((len(self._chances) - 1, i, event.player, job))
                if event.kind == "draw":
                    job = self._submit(_analyst().luck, game.state.copy(), actions[i])
                    self._luck.append((len(self._chances) - 1, i, event.player, job))
                game.play(game.turn, actions[i])
        if self._played.over and len(events) > self._events:
            self._chances.append(self._chance(self._played))
        self._events = len(events)

    def _chance(self, game: Game, judged: Future | None = None) -> Future:
        """``judged`` is the verdict on what was done here, which knows the strongest action."""
        return self._submit(_chance_for_seat_0, game.state.copy(), len(self._chances), judged)

    @staticmethod
    def _submit(work, *args) -> Future:
        job = _pool.submit(work, *args)
        job.add_done_callback(_report)
        return job

    def _jobs(self) -> list[Future]:
        return [self._deal, *self._chances, *(job for *_, job in self._moves + self._luck)]

    def cancel(self) -> None:
        for job in self._jobs():
            job.cancel()

    def _levels(self) -> dict[int, float]:
        """The chance of winning before each decision, by event, as its player could tell.

        Every decision is judged in deals of its own, so two in a row would not quite agree. But
        nothing is learned between playing a card and choosing a deck, so the best draw is worth
        exactly what the card played was. The first estimate of a turn stands for all of it, until
        a card is drawn.
        """
        levels, now, last = {}, None, None
        for turn, event, _, job in self._moves:
            if turn != last or self._played.events[event - 1].kind == "draw":
                now = None
            last, verdict = turn, _result(job)
            if verdict is None:
                if self._played.events[event].kind != "claim":
                    now = None
                continue
            if verdict.chance is not None:
                settled = verdict.certain or now is None
                levels[event] = verdict.chance if settled else now
            now = levels[event] - verdict.loss if event in levels else None
        return levels

    def seen_by(self, me: int) -> dict:
        """What is known so far. ``chances`` has a null for each position still to come."""
        jobs = self._jobs()
        chances = [_result(job) for job in self._chances]
        levels = self._levels()
        moves = [
            {
                "turn": turn,
                "event": event,
                "by": "me" if player == me else "opp",
                "loss": round(verdict.loss, 3),
                "better": verdict.better,
                "only": verdict.only,
                "chance": _round(levels.get(event)),
                "options": [
                    {"steps": o.steps, "loss": round(o.loss, 3), "played": o.played, "why": o.why}
                    for o in verdict.options
                ],
            }
            for turn, event, player, job in self._moves
            if (verdict := _result(job))
        ]
        deal = _result(self._deal)
        draws = [
            {
                "turn": turn,
                "event": event,
                "by": "me" if player == me else "opp",
                "luck": round(luck, 3),
            }
            for turn, event, player, job in self._luck
            if (luck := _result(job)) is not None
        ]
        return {
            "progress": sum(job.done() for job in jobs) / len(jobs),
            "chances": [c if c is None else round(c if me == 0 else 1 - c, 3) for c in chances],
            "moves": moves,
            "deal_luck": deal and round(deal if me == self._first else -deal, 3),
            "draws": draws,
        }


def _chance_for_seat_0(state, seed: int, judged: Future | None) -> float:
    # Jobs start in order, so the verdict is at least under way and this cannot wait forever.
    verdict = judged and judged.result()
    if verdict and verdict.certain:
        return float(state.turn == 0)
    return _analyst().chance(state, 0, seed, verdict.best if verdict else -1)


def _round(chance: float | None) -> float | None:
    return None if chance is None else round(chance, 3)


def _result(job: Future):
    if job.done() and not job.cancelled() and not job.exception():
        return job.result()
    return None


def _report(job: Future) -> None:
    if not job.cancelled() and job.exception():
        log.error("could not analyse a position", exc_info=job.exception())
