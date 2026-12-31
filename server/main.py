"""HTTP and WebSocket API.

    uvicorn server.main:app --reload

Every request carries ``Authorization: Bearer <token>`` (see ``auth.py``). Playing happens over a
WebSocket at ``/ws/{room}``: the client first sends ``{"type": "hello", "token": ...}``, then the
server sends the whole table after every change. Clients answer with one of the action ids listed
in ``view.legal``; they never need to know the rules.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from battleline import IllegalAction

from . import computer, config, ratings
from .auth import AuthError, AuthUnavailable, User, identify
from .rooms import Lobby, Room, Terms, settlements
from .storage import Unavailable, storage

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("battleline")

HELLO_TIMEOUT = 10
SETTLE_TIMEOUT = 20  # how long a stopping server waits for rating updates
CLIENT = Path(__file__).parent.parent / "client" / "dist"

lobby = Lobby()


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    async def sweep():
        while True:
            await asyncio.sleep(60)
            lobby.sweep()

    log.info("accounts %s", "enabled" if config.ACCOUNTS_ENABLED else "disabled (guest play only)")
    task = asyncio.create_task(sweep())
    yield
    task.cancel()
    for room in list(lobby.rooms.values()):
        lobby.remove(room)
    if settlements:
        await asyncio.wait(settlements, timeout=SETTLE_TIMEOUT)


app = FastAPI(title="Battle Line", lifespan=lifespan)
if config.ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.ALLOWED_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )


async def current_user(
    authorization: Annotated[str, Header()] = "",
    x_guest_name: Annotated[str | None, Header()] = None,
) -> User:
    try:
        return await identify(authorization.removeprefix("Bearer ").strip(), x_guest_name)
    except AuthError as error:
        raise HTTPException(401, str(error)) from error
    except AuthUnavailable as error:
        raise HTTPException(503, str(error)) from error


CurrentUser = Annotated[User, Depends(current_user)]


def find_room(room_id: str) -> Room:
    room = lobby.rooms.get(room_id)
    if room is None:
        raise HTTPException(404, "That game no longer exists.")
    return room


class BotGame(BaseModel):
    level: str = "general"
    advanced: bool = False


class Table(BaseModel):
    time_ms: int | None = Field(None, ge=60_000, le=3_600_000)
    increment_ms: int = Field(0, ge=0, le=60_000)
    rated: bool = False
    advanced: bool = False


@app.get("/api/me")
async def me(user: CurrentUser) -> dict:
    room = lobby.active_for(user.id)
    return {
        "id": user.id,
        "name": user.name,
        "guest": user.guest,
        "room": room and {"id": room.id, "status": room.status},
    }


@app.get("/api/ratings")
async def computer_ratings(user: CurrentUser) -> dict:
    """The caller's rating against the computer, and the bots'."""
    try:
        return {"me": await computer.player(user.id), "bots": await computer.current_bots()}
    except Unavailable as error:
        log.warning("no ratings against the computer: %s", error)
        return {"me": None, "bots": {}}


@app.get("/api/ranking")
async def computer_ranking(user: CurrentUser) -> list[dict]:
    try:
        bots = await computer.current_bots()
        players = await storage().ranking()
    except Unavailable as error:
        raise HTTPException(503, "The ranking is not available.") from error
    rows = [
        {"name": level.capitalize(), "bot": True, "me": False, **rating}
        for level, rating in bots.items()
        if rating
    ]
    rows += [
        {
            "name": row["name"],
            "bot": False,
            "me": row["player_id"] == user.id,
            **computer.shown_player(row),
        }
        for row in players
    ]
    return sorted(rows, key=lambda row: (row["provisional"], -row["rating"]))


@app.post("/api/bot-games")
async def play_bot(body: BotGame, user: CurrentUser) -> dict:
    try:
        room = lobby.open_with_bot(user, Terms(advanced=body.advanced), body.level)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return {"room": room.id}


@app.get("/api/tables")
async def tables() -> list[dict]:
    return [
        {
            "room": room.id,
            "creator": room.seats[0].user.name,
            "rating": room.creator_rating,
            **room.terms.public(),
        }
        for room in lobby.waiting()
    ]


@app.post("/api/tables")
async def open_table(body: Table, user: CurrentUser) -> dict:
    terms = Terms(**body.model_dump())
    if terms.rated and user.guest:
        raise HTTPException(403, "Sign in to play rated games.")
    if terms.rated and not terms.category:
        raise HTTPException(400, "Rated games need a clock.")
    rating = None if user.guest else await ratings.lookup(user.id, terms.category)
    room = lobby.open(user, terms)
    room.creator_rating = rating
    return {"room": room.id}


@app.post("/api/tables/{room_id}/join")
async def join_table(room_id: str, user: CurrentUser) -> dict:
    room = find_room(room_id)
    if room.terms.rated and user.guest:
        raise HTTPException(403, "Sign in to play rated games.")
    try:
        lobby.join(user, room)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    await room.broadcast()
    return {"room": room.id}


@app.delete("/api/tables/{room_id}")
async def cancel_table(room_id: str, user: CurrentUser) -> dict:
    room = find_room(room_id)
    if room.seat_of(user.id) != 0 or room.status != "waiting":
        raise HTTPException(403, "You can't cancel that game.")
    lobby.remove(room)
    return {"ok": True}


@app.get("/api/rooms/{room_id}/history")
async def history(room_id: str, user: CurrentUser) -> dict:
    room = find_room(room_id)
    seat = room.seat_of(user.id)
    if seat is None:
        raise HTTPException(403, "You are not playing in that game.")
    if room.game is None:
        raise HTTPException(409, "That game has not started.")
    return await asyncio.to_thread(room.history, seat)


def finished_room(room_id: str, user: User) -> tuple[Room, int]:
    room = find_room(room_id)
    seat = room.seat_of(user.id)
    if seat is None:
        raise HTTPException(403, "You did not play in that game.")
    if room.status != "over":
        raise HTTPException(409, "Replays open when the game is over.")
    return room, seat


@app.get("/api/rooms/{room_id}/replay")
async def replay(room_id: str, user: CurrentUser) -> dict:
    room, seat = finished_room(room_id, user)
    return await asyncio.to_thread(room.replay, seat)


@app.get("/api/rooms/{room_id}/review")
async def review(room_id: str, user: CurrentUser) -> dict:
    """Ask again until ``progress`` reaches 1."""
    room, seat = finished_room(room_id, user)
    return room.review(seat)


class BadMessage(Exception):
    pass


async def _receive(socket: WebSocket) -> dict:
    try:
        message = await socket.receive_json()
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        raise BadMessage from error
    if not isinstance(message, dict):
        raise BadMessage
    return message


@app.websocket("/ws/{room_id}")
async def play(socket: WebSocket, room_id: str) -> None:
    await socket.accept()
    room = seat = None
    try:
        hello = await asyncio.wait_for(_receive(socket), HELLO_TIMEOUT)
        name = hello.get("name")
        user = await identify(str(hello.get("token", "")), name if isinstance(name, str) else None)
        room = lobby.rooms.get(room_id)
        seat = room.seat_of(user.id) if room else None
        if seat is None:
            await _dismiss(socket, "That game no longer exists.")
            return
        if user.guest:
            room.seats[seat].user = user  # headers are ASCII only, so this name may be fuller
        await room.enter(seat, socket)
        while True:
            await _handle(socket, room, seat, await _receive(socket))
    except AuthError as error:
        await _dismiss(socket, str(error))
    except (asyncio.TimeoutError, AuthUnavailable, BadMessage):
        await _close(socket)  # without "gone", so that a client on a bad connection tries again
    except WebSocketDisconnect:
        pass
    finally:
        if room and seat is not None:
            await room.leave(seat, socket)


async def _dismiss(socket: WebSocket, message: str) -> None:
    """Tell the client not to come back."""
    with contextlib.suppress(WebSocketDisconnect, RuntimeError):
        await socket.send_json({"type": "gone", "message": message})
    await _close(socket)


async def _close(socket: WebSocket) -> None:
    with contextlib.suppress(WebSocketDisconnect, RuntimeError):
        await socket.close()


async def _handle(socket: WebSocket, room: Room, seat: int, message: dict) -> None:
    kind = message.get("type")
    if kind == "act":
        try:
            action, at = int(message["id"]), int(message["at"])
        except (KeyError, TypeError, ValueError, OverflowError):
            await _reply(socket, {"type": "error", "message": "That move was not understood."})
            return
    try:
        if kind == "act":
            await room.act(seat, action, at)
        elif kind == "resign":
            await room.resign(seat)
        elif kind == "rematch":
            await room.rematch(seat)
        elif kind == "ping":
            await _reply(socket, {"type": "pong"})
    except IllegalAction as error:
        await _reply(socket, {"type": "error", "message": str(error)})


async def _reply(socket: WebSocket, message: dict) -> None:
    try:
        await socket.send_json(message)
    except RuntimeError as error:  # closed from this side in the meantime
        raise WebSocketDisconnect from error


if CLIENT.is_dir():
    app.mount("/", StaticFiles(directory=CLIENT, html=True), name="client")
