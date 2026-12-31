"""Glicko-2 ratings, stored on the Supabase ``profiles`` table, one set per time control."""

from __future__ import annotations

import asyncio
import logging

import httpx

from . import config
from .glicko2 import update

log = logging.getLogger(__name__)

CATEGORIES = ("bullet", "blitz", "rapid")
PROVISIONAL_GAMES = 10
RETRY_DELAYS = (0.5, 2.0)  # seconds; after these a failed request counts as failed
DEFAULTS = {"rating": 1500, "rd": 350, "volatility": 0.06, "games_played": 0}


def category_for(time_ms: int | None) -> str | None:
    if time_ms is None:
        return None
    if time_ms < 5 * 60_000:
        return "bullet"
    return "blitz" if time_ms < 10 * 60_000 else "rapid"


def connect() -> httpx.AsyncClient:
    key = config.SUPABASE_SERVICE_KEY
    return httpx.AsyncClient(
        base_url=f"{config.SUPABASE_URL}/rest/v1",
        headers={"apikey": key, "Authorization": f"Bearer {key}"},
        timeout=8,
    )


async def _read(client: httpx.AsyncClient, user_id: str, category: str) -> dict:
    columns = {name: f"{category}_{name}" for name in DEFAULTS}
    reply = await client.get(
        "/profiles", params={"id": f"eq.{user_id}", "select": ",".join(columns.values())}
    )
    reply.raise_for_status()
    rows = reply.json()
    if not rows:
        raise LookupError("profile not found")
    return {
        name: default if rows[0].get(columns[name]) is None else rows[0][columns[name]]
        for name, default in DEFAULTS.items()
    }


async def _write(client: httpx.AsyncClient, user_id: str, category: str, row: dict) -> None:
    body = {f"{category}_{name}": value for name, value in row.items()}
    reply = await client.patch("/profiles", params={"id": f"eq.{user_id}"}, json=body)
    reply.raise_for_status()


async def retry(request, *args):
    for delay in RETRY_DELAYS:
        try:
            return await request(*args)
        except httpx.HTTPError as error:
            if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 404:
                raise  # such as a table that isn't there
            log.warning("ratings request failed, trying again: %s", error)
            await asyncio.sleep(delay)
    return await request(*args)


async def _write_all(client: httpx.AsyncClient, ids: list[str], category: str, old, new) -> None:
    """Write every row, or put back the old ones. The rows are absolute, so repeating is safe."""
    try:
        for user_id, row in zip(ids, new, strict=True):
            await retry(_write, client, user_id, category, row)
    except httpx.HTTPError:
        for user_id, row in zip(ids, old, strict=True):
            try:
                await retry(_write, client, user_id, category, row)
            except httpx.HTTPError as error:
                log.error("could not restore %s ratings of %s: %s", category, user_id, error)
        raise


def _shown(row: dict) -> dict:
    return {
        "rating": round(row["rating"]),
        "provisional": row["games_played"] < PROVISIONAL_GAMES,
    }


async def lookup(user_id: str, category: str | None) -> dict | None:
    if not category or not config.ACCOUNTS_ENABLED:
        return None
    try:
        async with connect() as client:
            return _shown(await _read(client, user_id, category))
    except (httpx.HTTPError, LookupError) as error:
        log.warning("rating lookup failed: %s", error)
        return None


_settling = asyncio.Lock()  # each update reads, computes and writes; two must not interleave


async def settle(ids: list[str], winner: int | None, category: str) -> list[dict] | None:
    """Update both players after a rated game. Returns before/after per seat, or None on failure."""
    if not config.ACCOUNTS_ENABLED:
        return None
    try:
        async with _settling, connect() as client:
            old = [await retry(_read, client, user_id, category) for user_id in ids]
            new = []
            for seat, me in enumerate(old):
                them = old[1 - seat]
                score = 0.5 if winner is None else float(winner == seat)
                rating, rd, volatility = update(
                    me["rating"], me["rd"], me["volatility"], them["rating"], them["rd"], score
                )
                new.append(
                    {
                        "rating": round(rating, 1),
                        "rd": round(rd, 1),
                        "volatility": volatility,
                        "games_played": me["games_played"] + 1,
                    }
                )
            await _write_all(client, ids, category, old, new)
    except (httpx.HTTPError, LookupError) as error:
        log.error("could not settle ratings: %s", error)
        return None
    return [{"before": _shown(a), "after": _shown(b)} for a, b in zip(old, new, strict=True)]
