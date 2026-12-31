"""Who is calling.

Signed-in players send their Supabase access token, which Supabase itself verifies. Guests send
``guest:<secret>``, a random string their browser made up and keeps; they can play unrated games.
A player's public id is never accepted as proof of identity.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import httpx

from . import config

GUEST_PREFIX = "guest:"
MIN_GUEST_SECRET = 24
CACHE_SECONDS = 300


class AuthError(Exception):
    pass


class AuthUnavailable(Exception):
    """The sign-in service did not answer. Worth trying again, unlike a refused token."""


@dataclass(frozen=True)
class User:
    id: str
    name: str
    guest: bool


_cache: dict[str, tuple[float, str]] = {}  # hashed access token -> (expiry, user id)


def clean_name(name: str | None, fallback: str) -> str:
    name = " ".join("".join(c for c in name or "" if c.isprintable()).split())[:20]
    return name or fallback


async def identify(token: str, guest_name: str | None = None) -> User:
    if token.startswith(GUEST_PREFIX):
        secret = token[len(GUEST_PREFIX) :]
        if len(secret) < MIN_GUEST_SECRET:
            raise AuthError("Invalid guest token.")
        digest = hashlib.sha256(secret.encode()).hexdigest()[:20]
        return User(f"guest-{digest}", clean_name(guest_name, "Guest"), True)
    if not token or not config.ACCOUNTS_ENABLED:
        raise AuthError("Please sign in.")
    if not (token.isascii() and token.isprintable()):  # it could not be sent as a header
        raise AuthError("Invalid token.")
    async with httpx.AsyncClient(timeout=8) as client:
        user_id = await _verify(client, token)
        name = await _display_name(client, user_id)
    return User(user_id, clean_name(name, "Player"), False)


async def _verify(client: httpx.AsyncClient, token: str) -> str:
    now = time.monotonic()
    key = hashlib.sha256(token.encode()).hexdigest()
    if key in _cache and _cache[key][0] > now:
        return _cache[key][1]
    try:
        reply = await client.get(
            f"{config.SUPABASE_URL}/auth/v1/user",
            headers={"apikey": config.SUPABASE_SERVICE_KEY, "Authorization": f"Bearer {token}"},
        )
    except httpx.HTTPError as error:
        raise AuthUnavailable("Could not reach the sign-in service.") from error
    if reply.status_code == 429 or reply.status_code >= 500:
        raise AuthUnavailable("The sign-in service is not answering. Please try again.")
    if reply.status_code != 200:
        raise AuthError("Your session has expired. Please sign in again.")
    for old in [k for k, (expiry, _) in _cache.items() if expiry <= now]:
        del _cache[old]
    user_id = reply.json()["id"]
    _cache[key] = (now + CACHE_SECONDS, user_id)
    return user_id


async def _display_name(client: httpx.AsyncClient, user_id: str) -> str | None:
    try:
        reply = await client.get(
            f"{config.SUPABASE_URL}/rest/v1/profiles",
            params={"id": f"eq.{user_id}", "select": "display_name"},
            headers={
                "apikey": config.SUPABASE_SERVICE_KEY,
                "Authorization": f"Bearer {config.SUPABASE_SERVICE_KEY}",
            },
        )
        rows = reply.json() if reply.status_code == 200 else []
    except httpx.HTTPError:
        rows = []
    return rows[0]["display_name"] if rows else None
