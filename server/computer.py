"""Ratings from games against the computer. docs/RATINGS.md explains the choices.

A player's rating is Glicko-2 and moves after every game. A bot's is worked out afresh from all
the games people have played against it, starting from what ``training.rate_bots`` measured.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from datetime import datetime, timezone

from battleline import Game
from battleline.ai.bot import LEVELS

from .auth import User
from .bots import MEASURED, identity
from .estimate import NEWCOMER, fit
from .glicko2 import update
from .ratings import DEFAULTS, PROVISIONAL_GAMES
from .storage import Unavailable, storage

log = logging.getLogger(__name__)

# How far a gap measured between bots may be off against people, as a standard deviation. A
# judgment: a bot can be good at beating bots.
TRANSFER = 100
VAGUE = 200  # a bot whose rating is less certain than this is shown without one
NEW_PLAYER = {
    "rating": DEFAULTS["rating"], "rd": DEFAULTS["rd"], "volatility": DEFAULTS["volatility"],
    "games": 0,
}  # fmt: skip

_settling = asyncio.Lock()


def _priors() -> dict[str, tuple[float, float]]:
    measured = json.loads(MEASURED.read_text())["bots"] if MEASURED.exists() else {}
    return {
        bot: (m["rating"], math.hypot(m["error"], TRANSFER) if m["error"] else 0.0)
        for bot, m in measured.items()
    }


async def estimates() -> dict[str, dict]:
    """``rating``, ``rd`` and number of ``games`` against people of every bot there has been."""
    results = await storage().results()
    priors = _priors()
    for bot in [*map(identity, LEVELS), *(r[1] for r in results)]:
        priors.setdefault(bot, NEWCOMER)
    games = dict.fromkeys(priors, 0)
    for _, bot, _, n in results:
        games[bot] += n
    return {
        bot: {"rating": rating, "rd": rd, "games": games[bot]}
        for bot, (rating, rd) in fit(results, priors).items()
    }


def shown_player(row: dict) -> dict:
    return {
        "rating": round(row["rating"]),
        "provisional": row["games"] < PROVISIONAL_GAMES,
        "games": row["games"],
    }


def shown_bot(row: dict) -> dict | None:
    """In tens, with the range that should hold the true value 19 times out of 20."""
    if row["rd"] > VAGUE:
        return None
    return {
        "rating": 10 * round(row["rating"] / 10),
        "margin": 10 * math.ceil(2 * row["rd"] / 10),
        "provisional": False,
        "games": row["games"],
    }


async def current_bots() -> dict[str, dict | None]:
    known = await estimates()
    return {level: shown_bot(known[identity(level)]) for level in LEVELS}


async def player(player_id: str) -> dict | None:
    row = await storage().player(player_id)
    return row and shown_player(row)


async def settle(game_id: str, user: User, level: str, bot: str, seat: int, game: Game):
    """Save a finished game and rate the player. Returns before and after, or None on failure."""
    score = 0.5 if game.winner is None else float(game.winner == seat)
    row = {
        "id": game_id,
        "played_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "player_id": user.id,
        "level": level,
        "bot": bot,
        "seat": seat,
        "score": score,
        "ending": "played" if game.resigned is None else game.events[-1].kind,
        "record": game.record(),
    }
    try:
        async with _settling:
            for _ in range(3):  # another server process may save a game of the same player
                old = await storage().player(user.id) or NEW_PLAYER
                opponent = (await estimates())[bot]
                rating, rd, volatility = update(
                    old["rating"], old["rd"], old["volatility"],
                    opponent["rating"], opponent["rd"], score,
                )  # fmt: skip
                new = {
                    "rating": round(rating, 1),
                    "rd": round(rd, 1),
                    "volatility": volatility,
                    "games": old["games"] + 1,
                }
                row |= {"rating_before": old["rating"], "rating_after": new["rating"]}
                owner = {"player_id": user.id, "name": user.name}
                if await storage().save(row, owner | new, old["games"]):
                    return {"before": shown_player(old), "after": shown_player(new)}
        raise Unavailable("the rating kept changing")
    except Unavailable as error:
        log.error("could not save a game against %s: %s", bot, error)
        return None
