"""Tables where games are played: seats, clocks, matches, and what each player is sent.

A room outlives a single game. After a game both players may ask for another; the rulebook's match
scoring (5 to the winner, one per Flag to the loser) accumulates, and the winner starts.
"""

from __future__ import annotations

import asyncio
import logging
import random
import secrets
import time
from dataclasses import dataclass, field

from fastapi import WebSocket

from battleline import Game, IllegalAction
from battleline.ai.bot import LEVELS, Bot

from . import ratings
from .auth import User

log = logging.getLogger(__name__)

WIN_POINTS = 5
BOT_DELAY = (0.5, 1.1)  # seconds between a bot's actions, so they can be followed
KEEP_FINISHED = 15 * 60
KEEP_ABANDONED = 2 * 60 * 60


@dataclass(frozen=True)
class Terms:
    """What the players agreed to play."""

    time_ms: int | None = None
    increment_ms: int = 0
    rated: bool = False
    advanced: bool = False

    @property
    def category(self) -> str | None:
        return ratings.category_for(self.time_ms)

    def public(self) -> dict:
        return {
            "time_ms": self.time_ms,
            "increment_ms": self.increment_ms,
            "rated": self.rated,
            "advanced": self.advanced,
            "category": self.category,
        }


@dataclass
class Seat:
    user: User
    bot: Bot | None = None
    sockets: set[WebSocket] = field(default_factory=set)
    points: int = 0
    remaining_ms: float = 0.0
    wants_rematch: bool = False

    @property
    def present(self) -> bool:
        return self.bot is not None or bool(self.sockets)


class Room:
    def __init__(self, creator: User, terms: Terms):
        self.id = secrets.token_urlsafe(9)
        self.terms = terms
        self.created = time.time()
        self.touched = time.monotonic()
        self.creator_rating: dict | None = None
        self.seats = [Seat(creator)]
        self.game: Game | None = None
        self.games_played = 0
        self.rating_changes: list[dict] | None = None
        self._turn_began = 0.0
        self._tasks: set[asyncio.Task] = set()
        self._clock: asyncio.TimerHandle | None = None

    # ── Lifecycle ────────────────────────────────────────────────────────────

    @property
    def status(self) -> str:
        if self.game is None:
            return "waiting"
        return "over" if self.game.over else "playing"

    def seat_of(self, user_id: str) -> int | None:
        return next((i for i, s in enumerate(self.seats) if s.user.id == user_id), None)

    def add_bot(self, level: str) -> None:
        name = {"recruit": "Recruit", "veteran": "Veteran", "general": "General"}[level]
        self.seats.append(Seat(User(f"bot-{level}", name, True), bot=Bot(level)))

    def start(self, first: int | None = None) -> None:
        """Deal a game. The winner of the last game starts; otherwise chance decides."""
        first = random.randrange(2) if first is None else first
        self.game = Game(first=first, advanced=self.terms.advanced)
        self.rating_changes = None
        self.touched = time.monotonic()
        for seat in self.seats:
            seat.wants_rematch = False
            seat.remaining_ms = self.terms.time_ms or 0
        self._turn_began = time.monotonic()
        self._after_action()

    def close(self) -> None:
        if self._clock:
            self._clock.cancel()
        for task in self._tasks:
            task.cancel()

    def stale(self) -> bool:
        idle = time.monotonic() - self.touched
        if any(s.sockets for s in self.seats):
            return False
        return idle > (KEEP_FINISHED if self.status == "over" else KEEP_ABANDONED)

    # ── Player requests ──────────────────────────────────────────────────────

    async def act(self, seat: int, action: int, at: int) -> None:
        """Play an action. ``at`` is how many actions the player had seen, so that a click made
        on an outdated view is refused instead of doing something unintended."""
        game = self._running()
        if at != len(game.actions):
            raise IllegalAction("The table has changed. Please try again.")
        if self._out_of_time():
            self._flag_fall()
        else:
            before = game.turn
            game.play(seat, action)
            self.touched = time.monotonic()
            if game.turn != before or game.over:
                self._stop_clock(before)
            self._after_action()
        await self.broadcast()

    async def resign(self, seat: int) -> None:
        game = self._running()
        self._stop_clock(game.turn)
        game.forfeit(seat, "resign")
        self._after_action()
        await self.broadcast()

    async def rematch(self, seat: int) -> None:
        if self.status != "over":
            raise IllegalAction("The game is still being played.")
        self.seats[seat].wants_rematch = True
        if all(s.wants_rematch or s.bot for s in self.seats):
            self.start(first=self.game.winner)
        await self.broadcast()

    def _running(self) -> Game:
        if self.game is None or self.game.over:
            raise IllegalAction("There is no game in progress.")
        return self.game

    # ── After every action ───────────────────────────────────────────────────

    def _after_action(self) -> None:
        self._arm_clock()
        if self.game.over:
            self._finish()
        elif self.seats[self.game.turn].bot:
            self._spawn(self._bot_turn(self.game))

    def _finish(self) -> None:
        self.games_played += 1
        self.touched = time.monotonic()
        winner = self.game.winner
        for i, seat in enumerate(self.seats):
            seat.points += WIN_POINTS if i == winner else self.game.flags_won(i)
        if self.terms.rated and self.terms.category:
            self._spawn(self._settle(self.game))

    async def _settle(self, game: Game) -> None:
        ids = [s.user.id for s in self.seats]
        changes = await ratings.settle(ids, game.winner, self.terms.category)
        if changes and self.game is game:
            self.rating_changes = changes
            await self.broadcast()

    async def _bot_turn(self, game: Game) -> None:
        await asyncio.sleep(random.uniform(*BOT_DELAY))
        if self.game is not game or game.over:
            return
        seat = game.turn
        action = await asyncio.to_thread(self.seats[seat].bot.choose, game)
        if self.game is game and not game.over:
            await self.act(seat, action, len(game.actions))

    def _spawn(self, coroutine) -> None:
        task = asyncio.get_running_loop().create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._reap)

    def _reap(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception():
            log.error("room %s: task failed", self.id, exc_info=task.exception())

    # ── Clocks ───────────────────────────────────────────────────────────────

    def _elapsed_ms(self) -> float:
        return (time.monotonic() - self._turn_began) * 1000

    def _out_of_time(self) -> bool:
        if not self.terms.time_ms:
            return False
        return self._elapsed_ms() >= self.seats[self.game.turn].remaining_ms

    def _stop_clock(self, seat: int) -> None:
        if self.terms.time_ms:
            left = self.seats[seat].remaining_ms - self._elapsed_ms()
            self.seats[seat].remaining_ms = max(0, left) + self.terms.increment_ms
        self._turn_began = time.monotonic()

    def _arm_clock(self) -> None:
        if self._clock:
            self._clock.cancel()
            self._clock = None
        if self.terms.time_ms and not self.game.over:
            wait = (self.seats[self.game.turn].remaining_ms - self._elapsed_ms()) / 1000
            loop = asyncio.get_running_loop()
            self._clock = loop.call_later(max(0, wait), self._time_up, self.game)

    def _time_up(self, game: Game) -> None:
        if self.game is game and not game.over and self._out_of_time():
            self._flag_fall()
            self._spawn(self.broadcast())

    def _flag_fall(self) -> None:
        seat = self.game.turn
        self.seats[seat].remaining_ms = 0
        self.game.forfeit(seat, "timeout")
        self._after_action()

    # ── Talking to players ───────────────────────────────────────────────────

    def message(self, me: int) -> dict:
        opp = 1 - me
        other = self.seats[opp] if len(self.seats) > 1 else None
        out = {
            "type": "state",
            "room": self.id,
            "status": self.status,
            "terms": self.terms.public(),
            "names": {
                "me": self.seats[me].user.name,
                "opp": other.user.name if other else None,
            },
            "bot": bool(other and other.bot),
            "opp_present": bool(other and other.present),
        }
        if self.game is None:
            return out
        out |= {
            "at": len(self.game.actions),
            "game_number": self.games_played + (0 if self.game.over else 1),
            "view": self.game.view(me),
            "events": [
                {**e.seen_by(me), "by": "me" if e.player == me else "opp"} for e in self.game.events
            ],
            "points": {"me": self.seats[me].points, "opp": other.points},
            "rematch": {"me": self.seats[me].wants_rematch, "opp": other.wants_rematch},
            "ratings": self.rating_changes
            and {"me": self.rating_changes[me], "opp": self.rating_changes[opp]},
            "clock": self._clock_view(me),
        }
        return out

    def _clock_view(self, me: int) -> dict | None:
        if not self.terms.time_ms:
            return None
        left = [s.remaining_ms for s in self.seats]
        if not self.game.over:
            left[self.game.turn] = max(0, left[self.game.turn] - self._elapsed_ms())
        return {"me": round(left[me]), "opp": round(left[1 - me])}

    async def broadcast(self) -> None:
        for i, seat in enumerate(self.seats):
            if not seat.sockets:
                continue
            message = self.message(i)
            for socket in list(seat.sockets):
                try:
                    await socket.send_json(message)
                except Exception:  # the socket's own handler cleans up after a dropped connection
                    seat.sockets.discard(socket)

    def replay(self, me: int) -> dict:
        """Every position of the finished game, with both hands face up."""
        record = self.game.record()
        game = Game(first=record["first"], advanced=record["advanced"], order=record["order"])
        frames = [game.view(me, reveal=True)]
        for action in record["actions"]:
            game.play(game.turn, action)
            frames.append(game.view(me, reveal=True))
        events = [
            {**e.seen_by(None), "by": "me" if e.player == me else "opp"} for e in self.game.events
        ]
        for frame in frames:
            frame["legal"] = []
        return {"names": self.message(me)["names"], "frames": frames, "events": events}


class Lobby:
    def __init__(self):
        self.rooms: dict[str, Room] = {}

    def open(self, creator: User, terms: Terms) -> Room:
        self.cancel_waiting(creator.id)
        room = Room(creator, terms)
        self.rooms[room.id] = room
        return room

    def open_with_bot(self, creator: User, terms: Terms, level: str) -> Room:
        if level not in LEVELS:
            raise ValueError("Unknown opponent.")
        room = self.open(creator, terms)
        room.add_bot(level)
        room.start()
        return room

    def join(self, user: User, room: Room) -> None:
        if room.status != "waiting":
            raise ValueError("That game has already started.")
        if room.seat_of(user.id) is not None:
            raise ValueError("You can't join your own game.")
        self.cancel_waiting(user.id)
        room.seats.append(Seat(user))
        room.start()

    def cancel_waiting(self, user_id: str) -> None:
        for room in list(self.rooms.values()):
            if room.status == "waiting" and room.seat_of(user_id) == 0:
                self.remove(room)

    def remove(self, room: Room) -> None:
        room.close()
        self.rooms.pop(room.id, None)

    def waiting(self) -> list[Room]:
        return sorted(
            (r for r in self.rooms.values() if r.status == "waiting"), key=lambda r: r.created
        )

    def active_for(self, user_id: str) -> Room | None:
        mine = [
            r
            for r in self.rooms.values()
            if r.status in ("waiting", "playing") and r.seat_of(user_id) is not None
        ]
        return max(mine, key=lambda r: r.touched, default=None)

    def sweep(self) -> None:
        for room in list(self.rooms.values()):
            if room.stale():
                self.remove(room)
