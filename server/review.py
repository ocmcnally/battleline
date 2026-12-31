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
    """Chances of winning before every turn and at the end, and a verdict on every decision."""

    def __init__(self, finished: Game):
        record, events = finished.record(), finished.events
        game = Game(first=record["first"], advanced=record["advanced"], order=record["order"])
        self._chances: list[Future] = []  # for seat 0
        self._moves: list[tuple[int, int, int, Future]] = []  # turn, event, player
        by = None
        for i, event in enumerate(events):
            if event.player != by:
                by = event.player
                self._chances.append(self._chance(game))
            if i < len(record["actions"]):  # a resignation or a lost clock is not a decision
                action = record["actions"][i]
                job = _pool.submit(analyst().judge, game.state.copy(), action, i)
                self._moves.append((len(self._chances) - 1, i, event.player, job))
                game.play(game.turn, action)
        self._chances.append(self._chance(finished))
        for job in self._jobs():
            job.add_done_callback(_report)

    def _chance(self, game: Game) -> Future:
        return _pool.submit(analyst().chance, game.state.copy(), 0, len(self._chances))

    def _jobs(self) -> list[Future]:
        return self._chances + [job for *_, job in self._moves]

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
                "grade": verdict.grade,
                "loss": round(verdict.loss, 3),
                "better": verdict.better,
            }
            for turn, event, player, job in self._moves
            if (verdict := _result(job))
        ]
        return {
            "progress": sum(job.done() for job in jobs) / len(jobs),
            "chances": [c if c is None else round(c if me == 0 else 1 - c, 3) for c in chances],
            "moves": moves,
        }


def _result(job: Future):
    if job.done() and not job.cancelled() and not job.exception():
        return job.result()
    return None


def _report(job: Future) -> None:
    if not job.cancelled() and job.exception():
        log.error("could not analyse a position", exc_info=job.exception())
