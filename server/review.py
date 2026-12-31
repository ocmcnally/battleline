"""Analyses a finished game in the background, so that players can watch it fill in."""

from __future__ import annotations

import logging
import os
from concurrent.futures import Future, ThreadPoolExecutor

from battleline import Game
from battleline.ai.bot import analyst

log = logging.getLogger(__name__)

# Shared by all reviews: one waits for another, and bots keep some of the processor.
_pool = ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2)), "review")


class Review:
    """Chances of winning before every turn and at the end, verdicts on every decision, and luck."""

    def __init__(self, finished: Game):
        record, events = finished.record(), finished.events
        game = Game(first=record["first"], advanced=record["advanced"], order=record["order"])
        self._chances: list[Future] = []  # for seat 0
        self._moves: list[tuple[int, int, int, Future]] = []  # turn, event, player
        self._luck: list[tuple[int, int, int, Future]] = []  # the same, for draws
        self._first = game.turn
        self._deal = _pool.submit(analyst().deal_luck, game.state.copy())
        by = None
        for i, event in enumerate(events):
            job = None
            if i < len(record["actions"]):  # a resignation or a lost clock is not a decision
                action = record["actions"][i]
                job = _pool.submit(analyst().judge, game.state.copy(), action, i)
            if event.player != by:
                by = event.player
                self._chances.append(self._chance(game, job))
            if job:
                self._moves.append((len(self._chances) - 1, i, event.player, job))
                if event.kind == "draw":
                    job = _pool.submit(analyst().luck, game.state.copy(), action)
                    self._luck.append((len(self._chances) - 1, i, event.player, job))
                game.play(game.turn, action)
        self._chances.append(self._chance(finished))
        for job in self._jobs():
            job.add_done_callback(_report)

    def _chance(self, game: Game, judged: Future | None = None) -> Future:
        """``judged`` is the verdict on what was done here, which knows the strongest action."""
        return _pool.submit(_chance_for_seat_0, game.state.copy(), len(self._chances), judged)

    def _jobs(self) -> list[Future]:
        return [self._deal, *self._chances, *(job for *_, job in self._moves + self._luck)]

    def cancel(self) -> None:
        for job in self._jobs():
            job.cancel()

    def seen_by(self, me: int) -> dict:
        """What is known so far. ``chances`` has a null for each position still to come."""
        jobs = self._jobs()
        chances = [_result(job) for job in self._chances]
        moves = [
            {
                "turn": turn,
                "event": event,
                "by": "me" if player == me else "opp",
                "loss": round(verdict.loss, 3),
                "better": verdict.better,
                "only": verdict.only,
                "chance": verdict.chance and round(verdict.chance, 3),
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
    return analyst().chance(state, 0, seed, verdict.best if verdict else -1)


def _result(job: Future):
    if job.done() and not job.cancelled() and not job.exception():
        return job.result()
    return None


def _report(job: Future) -> None:
    if not job.cancelled() and job.exception():
        log.error("could not analyse a position", exc_info=job.exception())
