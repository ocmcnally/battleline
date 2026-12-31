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
from dataclasses import dataclass, field, replace

from fastapi import WebSocket

from battleline import Game, IllegalAction
from battleline.ai.bot import LEVELS, Bot

from . import computer, ratings
from .auth import User
from .bots import identity
from .review import Review, bot_thinking
from .storage import Unavailable

log = logging.getLogger(__name__)

WIN_POINTS = 5
BOT_DELAY = (0.5, 1.1)  # seconds between a bot's actions, so they can be followed
MAX_BOT_ROOMS = 5  # per player; older ones that nobody is watching are dropped
OWNER_AWAY = 60  # seconds a table stays on offer after its owner's connection drops
KEEP_FINISHED = 15 * 60
KEEP_ABANDONED = 2 * 60 * 60
BOT_GAME_WAITS = 24 * 60 * 60  # a player who does nothing for this long loses to the computer

settlements: set[asyncio.Task] = set()  # rating updates under way; these outlive their room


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
class Feed:
    """One connection's outgoing states, sent by its own task so that nobody waits for it."""

    changed: asyncio.Event
    task: asyncio.Task | None = None


@dataclass
class Seat:
    user: User
    bot: Bot | None = None
    level: str = ""
    identity: str = ""  # which version of the bot this is; see ``bots.py``
    rating: dict | None = None
    sockets: dict[WebSocket, Feed] = field(default_factory=dict)
    last_seen: float = field(default_factory=time.monotonic)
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
        self.rating_changes: list[dict | None] | None = None
        self._turn_began = 0.0
        self._review: Review | None = None
        self._tasks: set[asyncio.Task] = set()
        self._settling: asyncio.Task | None = None
        self._clock: asyncio.TimerHandle | None = None
        self._closed = False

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
        user = User(f"bot-{level}", name, True)
        self.seats.append(Seat(user, bot=Bot(level), level=level, identity=identity(level)))

    def start(self, first: int | None = None) -> None:
        """Deal a game. The winner of the last game starts; otherwise chance decides."""
        first = random.randrange(2) if first is None else first
        self.game = Game(first=first, advanced=self.terms.advanced)
        self.rating_changes = None
        self._drop_review()
        self.touched = time.monotonic()
        for seat in self.seats:
            seat.wants_rematch = False
            seat.remaining_ms = self.terms.time_ms or 0
        self._turn_began = time.monotonic()
        self._spawn(self._look_up_ratings(self.game))
        self._after_action()

    def close(self) -> None:
        self._closed = True
        self._drop_review()
        self._notify()
        if self._clock:
            self._clock.cancel()
        for task in self._tasks:
            task.cancel()

    def stale(self) -> bool:
        idle = time.monotonic() - self.touched
        if any(s.sockets for s in self.seats):
            return False
        if self.status == "over":
            return idle > KEEP_FINISHED
        return idle > (BOT_GAME_WAITS if self.against_bot else KEEP_ABANDONED)

    @property
    def against_bot(self) -> bool:
        return self.seats[-1].bot is not None

    @property
    def at_stake(self) -> bool:
        """Whether leaving now means losing: a bot game in which the player has played a card."""
        return (
            self.against_bot
            and self.status == "playing"
            and any(event.player == 0 for event in self.game.events)
        )

    def deserted(self) -> bool:
        """The bot has waited long enough. (If the bot itself hangs, nobody loses.)"""
        idle = time.monotonic() - self.touched
        return self.at_stake and self.game.turn == 0 and idle > BOT_GAME_WAITS

    def lose_by_leaving(self) -> None:
        self.game.forfeit(0, "abandon")
        self._after_action()
        self._notify()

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
        if self._out_of_time():
            self._flag_fall()
        else:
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
        if self._review:
            self._review.follow()
        else:
            self._review = Review(self.game)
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
        if self.terms.rated and (self.against_bot or self.terms.category):
            task = asyncio.get_running_loop().create_task(self._settle(self.game))
            self._settling = task
            settlements.add(task)
            task.add_done_callback(settlements.discard)
            task.add_done_callback(self._reap)

    async def _settle(self, game: Game) -> None:
        if self.against_bot:
            me, bot = self.seats
            name = f"{self.id}-{self.games_played}"
            change = await computer.settle(name, me.user, bot.level, bot.identity, 0, game)
            changes = change and [change, None]
        else:
            ids = [s.user.id for s in self.seats]
            changes = await ratings.settle(ids, game.winner, self.terms.category)
        if changes and self.game is game:
            self.rating_changes = changes
            for seat, change in zip(self.seats, changes, strict=True):
                if change:
                    seat.rating = change["after"]
            await self.broadcast()

    async def _look_up_ratings(self, game: Game) -> None:
        if self._settling:
            await asyncio.wait([self._settling])  # or the last game would be missing
        if self.against_bot:
            me, bot = self.seats
            try:
                found = [
                    await computer.player(me.user.id),
                    (await computer.current_bots())[bot.level],
                ]
            except Unavailable as error:
                log.warning("no ratings against the computer: %s", error)
                return
        else:
            category = self.terms.category
            found = [
                None if s.user.guest else await ratings.lookup(s.user.id, category)
                for s in self.seats
            ]
        if self.game is game and not game.over:
            for seat, rating in zip(self.seats, found, strict=True):
                seat.rating = rating
            await self.broadcast()

    async def _bot_turn(self, game: Game) -> None:
        await asyncio.sleep(random.uniform(*BOT_DELAY))
        if self.game is not game or game.over:
            return
        seat = game.turn
        with bot_thinking():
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
        if self.game is not game or game.over:
            return
        if self._out_of_time():
            self._flag_fall()
            self._spawn(self.broadcast())
        else:
            self._arm_clock()  # uvloop rounds to milliseconds, so a timer can fire a little early

    def _flag_fall(self) -> None:
        seat = self.game.turn
        self.seats[seat].remaining_ms = 0
        self.game.forfeit(seat, "timeout")
        self._after_action()

    # ── Talking to players ───────────────────────────────────────────────────

    @property
    def game_number(self) -> int:
        return self.games_played + (0 if self.game.over else 1)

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
            "game_number": self.game_number,
            "view": self.game.view(me, reveal=self.game.over),
            "events": [
                {**e.seen_by(me), "by": "me" if e.player == me else "opp"} for e in self.game.events
            ],
            "points": {"me": self.seats[me].points, "opp": other.points},
            "rematch": {"me": self.seats[me].wants_rematch, "opp": other.wants_rematch},
            "ratings": {"me": self.seats[me].rating, "opp": other.rating},
            "rating_changes": self.rating_changes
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

    async def enter(self, me: int, socket: WebSocket) -> None:
        feed = self.seats[me].sockets[socket] = Feed(asyncio.Event())
        feed.task = asyncio.get_running_loop().create_task(self._feed(me, socket, feed.changed))
        feed.task.add_done_callback(self._reap)
        await self.broadcast()

    async def leave(self, me: int, socket: WebSocket) -> None:
        seat = self.seats[me]
        feed = seat.sockets.pop(socket, None)
        if feed is None:
            return
        feed.task.cancel()
        if not seat.sockets:
            seat.last_seen = time.monotonic()
            seat.wants_rematch = False  # or a new game could start against an empty chair
        await self.broadcast()

    async def _feed(self, me: int, socket: WebSocket, changed: asyncio.Event) -> None:
        """Send the newest state after every change. A slow connection skips the ones between."""
        while True:
            await changed.wait()
            changed.clear()
            closing = self._closed
            gone = {"type": "gone", "message": "That game no longer exists."}
            message = gone if closing else self.message(me)
            try:
                await socket.send_json(message)
                if closing:
                    await socket.close()
                    return
            except Exception:
                return  # the connection dropped; its own handler cleans up

    def _notify(self) -> None:
        for seat in self.seats:
            for feed in seat.sockets.values():
                feed.changed.set()

    async def broadcast(self) -> None:
        self._notify()

    def history(self, me: int) -> dict:
        """The table as ``me`` saw it before each turn so far, for looking back.

        The opponent's hands are included only once the game is over.
        """
        return {"game_number": self.game_number, "frames": _before_each_turn(self.game, me)}

    def replay(self, me: int) -> dict:
        """The finished game: the table before each turn and at the end, with both hands."""
        finished = self.game  # a rematch may replace it while this runs in a worker thread
        end = finished.view(me, reveal=True) | {"legal": []}
        events = [
            {**e.seen_by(None), "by": "me" if e.player == me else "opp"} for e in finished.events
        ]
        frames = [*_before_each_turn(finished, me), end]
        return {"names": self.message(me)["names"], "frames": frames, "events": events}

    def review(self, me: int) -> dict:
        """The analysis of the finished game as far as it has got."""
        return self._review.seen_by(me)

    def _drop_review(self) -> None:
        if self._review:
            self._review.cancel()
            self._review = None


def _before_each_turn(current: Game, me: int) -> list[dict]:
    reveal = current.over
    record, events = current.record(), list(current.events)
    game = Game(first=record["first"], advanced=record["advanced"], order=record["order"])
    actions = iter(record["actions"])
    frames, by = [], None
    for event in events:
        if event.player != by:
            frames.append(game.view(me, reveal=reveal) | {"legal": []})
            by = event.player
        action = next(actions, None)  # a resignation or a lost clock is not an action
        if action is not None:
            game.play(game.turn, action)
    return frames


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
        old = [r for r in self.rooms.values() if r.seat_of(creator.id) == 0 and r.against_bot]
        old.sort(key=lambda r: r.at_stake)  # a game that would be lost by it goes last
        for room in old[: max(0, len(old) + 1 - MAX_BOT_ROOMS)]:
            if not room.seats[0].sockets:
                if room.at_stake:
                    room.lose_by_leaving()
                self.remove(room)
        room = self.open(creator, replace(terms, rated=True))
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
        """Tables on offer. One whose owner is away can still be joined through its link."""
        recent = time.monotonic() - OWNER_AWAY
        return sorted(
            (
                r
                for r in self.rooms.values()
                if r.status == "waiting" and (r.seats[0].sockets or r.seats[0].last_seen > recent)
            ),
            key=lambda r: r.created,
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
            if room.deserted():
                room.lose_by_leaving()
            elif room.stale():
                self.remove(room)
