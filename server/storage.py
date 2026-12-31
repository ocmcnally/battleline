"""Where ratings and records of games against the computer are kept.

Supabase when it is configured, otherwise a SQLite file next to the code. Both offer the same few
methods. ``Unavailable`` means the answer is not to be had right now, which includes a Supabase
project that hasn't had ``supabase/migrations`` applied; games go on without ratings then.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Protocol

import httpx

from . import config, ratings
from .estimate import Result

RANKING_LENGTH = 100
PAGE = 500


class Unavailable(Exception):
    pass


class Storage(Protocol):
    async def player(self, player_id: str) -> dict | None:
        """A player's ``rating``, ``rd``, ``volatility`` and ``games``, if they have played."""

    async def save(self, game: dict, player: dict, seen: int) -> bool:
        """Keep a finished game together with the player's new rating, or neither.

        ``seen`` is the number of games the new rating was worked out from. False means that
        another game got in first. Saving the same game twice changes nothing.
        """

    async def ranking(self) -> list[dict]:
        """The best players: their ``player_id``, ``name`` and rating columns."""

    async def results(self) -> list[Result]:
        """What each player scored against each bot, over all games."""

    async def games(self, offset: int) -> list[dict]:
        """Saved games, newest first, up to ``PAGE`` at a time."""


SCHEMA = """
create table if not exists computer_ratings (
    player_id text primary key,
    name text not null,
    rating real not null,
    rd real not null,
    volatility real not null,
    games integer not null
);
create table if not exists computer_games (
    id text primary key,
    played_at text not null,
    player_id text not null,
    level text not null,
    bot text not null,
    seat integer not null,
    score real not null,
    ending text not null,
    rating_before real not null,
    rating_after real not null,
    record text not null
);
create index if not exists computer_games_played_at on computer_games (played_at);
"""


class LocalStorage:
    def __init__(self, path: Path):
        self.path = path

    async def _run(self, work):
        def run():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=8, isolation_level=None)) as db:
                db.row_factory = sqlite3.Row
                db.executescript(SCHEMA)
                return work(db)

        try:
            return await asyncio.to_thread(run)
        except (sqlite3.Error, OSError) as error:
            raise Unavailable(str(error)) from error

    async def player(self, player_id: str) -> dict | None:
        def work(db):
            row = db.execute(
                "select rating, rd, volatility, games from computer_ratings where player_id = ?",
                (player_id,),
            ).fetchone()
            return row and dict(row)

        return await self._run(work)

    async def save(self, game: dict, player: dict, seen: int) -> bool:
        def work(db):
            with db:
                db.execute("begin immediate")
                if db.execute(
                    "select 1 from computer_games where id = ?", (game["id"],)
                ).fetchone():
                    return True
                row = db.execute(
                    "select games from computer_ratings where player_id = ?", (player["player_id"],)
                ).fetchone()
                if (row["games"] if row else 0) != seen:
                    return False
                _insert(
                    db, "insert", "computer_games", game | {"record": json.dumps(game["record"])}
                )
                _insert(db, "insert or replace", "computer_ratings", player)
                return True

        return await self._run(work)

    async def ranking(self) -> list[dict]:
        # Everyone who plays here is a guest, so guests are listed.
        query = f"select * from computer_ratings order by rating desc limit {RANKING_LENGTH}"
        return await self._run(lambda db: [dict(r) for r in db.execute(query)])

    async def results(self) -> list[Result]:
        query = "select player_id, bot, sum(score), count(*) from computer_games group by 1, 2"
        return await self._run(lambda db: [tuple(r) for r in db.execute(query)])

    async def games(self, offset: int) -> list[dict]:
        query = "select * from computer_games order by played_at desc, id limit ? offset ?"

        def work(db):
            rows = [dict(r) for r in db.execute(query, (PAGE, offset))]
            return [r | {"record": json.loads(r["record"])} for r in rows]

        return await self._run(work)


def _insert(db: sqlite3.Connection, verb: str, table: str, row: dict) -> None:
    names, marks = ", ".join(row), ", ".join("?" * len(row))
    db.execute(f"{verb} into {table} ({names}) values ({marks})", tuple(row.values()))


class SupabaseStorage:
    async def _call(self, method: str, path: str, **kwargs):
        async def request():
            async with ratings.connect() as client:
                reply = await client.request(method, path, **kwargs)
            reply.raise_for_status()
            return reply.json()

        try:
            return await ratings.retry(request)
        except (httpx.HTTPError, ValueError) as error:
            raise Unavailable(str(error)) from error

    async def player(self, player_id: str) -> dict | None:
        columns = "rating,rd,volatility,games"
        rows = await self._call(
            "GET", "/computer_ratings", params={"player_id": f"eq.{player_id}", "select": columns}
        )
        return rows[0] if rows else None

    async def save(self, game: dict, player: dict, seen: int) -> bool:
        body = {"game": game, "player": player, "seen": seen}
        return await self._call("POST", "/rpc/save_computer_game", json=body)

    async def ranking(self) -> list[dict]:
        params = {
            "player_id": "not.like.guest-*",  # anyone can be any number of guests
            "order": "rating.desc",
            "limit": RANKING_LENGTH,
        }
        return await self._call("GET", "/computer_ratings", params=params)

    async def results(self) -> list[Result]:
        return [tuple(r) for r in await self._call("POST", "/rpc/computer_results", json={})]

    async def games(self, offset: int) -> list[dict]:
        params = {"order": "played_at.desc,id", "limit": PAGE, "offset": offset}
        return await self._call("GET", "/computer_games", params=params)


def storage() -> Storage:
    return SupabaseStorage() if config.ACCOUNTS_ENABLED else LocalStorage(config.DATA_FILE)
