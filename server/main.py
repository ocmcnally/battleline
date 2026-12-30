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

from . import config, ratings
from .auth import AuthError, User, identify
from .rooms import Lobby, Room, Terms

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("battleline")

HELLO_TIMEOUT = 10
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


@app.get("/api/rooms/{room_id}/replay")
async def replay(room_id: str, user: CurrentUser) -> dict:
    room = find_room(room_id)
    seat = room.seat_of(user.id)
    if seat is None:
        raise HTTPException(403, "You did not play in that game.")
    if room.status != "over":
        raise HTTPException(409, "Replays open when the game is over.")
    return await asyncio.to_thread(room.replay, seat)


@app.websocket("/ws/{room_id}")
async def play(socket: WebSocket, room_id: str) -> None:
    await socket.accept()
    room = seat = None
    try:
        hello = await asyncio.wait_for(socket.receive_json(), HELLO_TIMEOUT)
        user = await identify(str(hello.get("token", "")), hello.get("name"))
        room = lobby.rooms.get(room_id)
        seat = room.seat_of(user.id) if room else None
        if seat is None:
            await socket.send_json({"type": "gone", "message": "That game no longer exists."})
            await socket.close()
            return
        if user.guest:
            room.seats[seat].user = user  # headers are ASCII only, so this name may be fuller
        room.seats[seat].sockets.add(socket)
        await room.broadcast()
        while True:
            await _handle(socket, room, seat, await socket.receive_json())
    except (AuthError, TimeoutError) as error:
        await socket.send_json({"type": "gone", "message": str(error) or "Timed out."})
        await socket.close()
    except (WebSocketDisconnect, ValueError, AttributeError):
        pass  # closed, or sent something that is not one of our messages
    finally:
        if room and seat is not None:
            room.seats[seat].sockets.discard(socket)
            await room.broadcast()


async def _handle(socket: WebSocket, room: Room, seat: int, message: dict) -> None:
    kind = message.get("type")
    try:
        if kind == "act":
            await room.act(seat, int(message["id"]), int(message["at"]))
        elif kind == "resign":
            await room.resign(seat)
        elif kind == "rematch":
            await room.rematch(seat)
        elif kind == "ping":
            await socket.send_json({"type": "pong"})
    except (IllegalAction, KeyError, TypeError) as error:
        await socket.send_json({"type": "error", "message": str(error)})


if CLIENT.is_dir():
    app.mount("/", StaticFiles(directory=CLIENT, html=True), name="client")
