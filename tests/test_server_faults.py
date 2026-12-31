"""Bad connections, races, hostile clients and a misbehaving Supabase."""

import asyncio
import json
import time

import pytest

pytest.importorskip("fastapi")

import httpx  # noqa: E402
from fastapi import WebSocketDisconnect  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from battleline import Game  # noqa: E402
from server import auth, config, main, ratings, rooms  # noqa: E402
from server.auth import User  # noqa: E402
from tests.test_server import ANN, BOB, api, hello, start_pair, state  # noqa: E402, F401

ANN_TOKEN, BOB_TOKEN = (h["Authorization"].removeprefix("Bearer ") for h in (ANN, BOB))


class FakeSocket:
    """Stands in for a WebSocket at ``main.play``; can stop reading like a bad connection."""

    def __init__(self, token, blocked=False, silent=False):
        self.inbox = asyncio.Queue()
        self.sent = []
        self.blocked, self.closed = blocked, False
        if not silent:
            self.inbox.put_nowait({"type": "hello", "token": token, "name": "X"})

    async def accept(self):
        pass

    async def receive_json(self):
        message = await self.inbox.get()
        if message is None:
            raise WebSocketDisconnect()
        return message

    async def send_json(self, message):
        if self.blocked:
            await asyncio.sleep(0.5)
        self.sent.append(json.loads(json.dumps(message)))

    async def close(self, *args, **kwargs):
        self.closed = True

    def types(self):
        return [m["type"] for m in self.sent]


def pair(terms, first=0):
    ann, bob = User("a", "Ann", False), User("b", "Bob", False)
    room = rooms.Room(ann, terms)
    room.seats.append(rooms.Seat(bob))
    room.start(first=first)
    return room


async def settle_down():
    for _ in range(20):
        await asyncio.sleep(0)


# ── Clocks ───────────────────────────────────────────────────────────────────


def test_a_timer_that_fires_early_is_set_again():
    # uvloop, which uvicorn uses in production, rounds timers to whole milliseconds.
    async def body():
        room = pair(rooms.Terms(time_ms=60))
        room._clock.cancel()
        room._time_up(room.game)  # a moment too soon
        assert not room.game.over
        await asyncio.sleep(0.15)
        assert room.game.over and room.game.winner == 1

    asyncio.run(body())


def test_resigning_after_the_opponents_time_ran_out_is_a_win():
    async def body():
        room = pair(rooms.Terms(time_ms=60_000))
        room.seats[0].remaining_ms = 0  # seat 0 is to move; its timer has not been served yet
        await room.resign(1)
        assert room.game.winner == 1 and room.game.events[-1].kind == "timeout"
        room.close()

    asyncio.run(body())


# ── Connections ──────────────────────────────────────────────────────────────


@pytest.fixture
def lobby(monkeypatch):
    monkeypatch.setattr(config, "ACCOUNTS_ENABLED", False)
    main.lobby.rooms.clear()
    yield main.lobby
    main.lobby.rooms.clear()


def test_a_stuck_connection_does_not_hold_up_the_other_player(lobby):
    async def body():
        ann, bob = await auth.identify(ANN_TOKEN), await auth.identify(BOB_TOKEN)
        room = lobby.open(ann, rooms.Terms())
        lobby.join(bob, room)
        stuck, fine = FakeSocket(ANN_TOKEN, blocked=True), FakeSocket(BOB_TOKEN)
        tasks = [asyncio.create_task(main.play(s, room.id)) for s in (stuck, fine)]
        await settle_down()
        before = len(fine.sent)
        seat = room.game.turn
        move = asyncio.create_task(room.act(seat, room.game.legal_actions()[0], 0))
        await settle_down()
        assert move.done()
        assert len(fine.sent) > before and fine.sent[-1]["at"] == 1
        for task in (*tasks, move):
            task.cancel()
        room.close()

    asyncio.run(body())


def test_a_slow_connection_ends_on_the_newest_state(lobby):
    async def body():
        ann, bob = await auth.identify(ANN_TOKEN), await auth.identify(BOB_TOKEN)
        room = lobby.open(ann, rooms.Terms())
        lobby.join(bob, room)
        socket = FakeSocket(ANN_TOKEN)
        send, slow = socket.send_json, [0.05]

        async def uneven(message):
            await asyncio.sleep(slow.pop() if slow else 0)
            await send(message)

        socket.send_json = uneven
        task = asyncio.create_task(main.play(socket, room.id))
        await settle_down()
        await room.act(room.game.turn, room.game.legal_actions()[0], 0)
        await asyncio.sleep(0.1)
        assert socket.sent[-1]["at"] == 1
        task.cancel()
        room.close()

    asyncio.run(body())


def test_a_late_hello_does_not_tell_the_client_to_give_up(lobby, monkeypatch):
    monkeypatch.setattr(main, "HELLO_TIMEOUT", 0.01)

    async def body():
        socket = FakeSocket(ANN_TOKEN, silent=True)
        await main.play(socket, "any")
        assert socket.closed and socket.types() == []  # "gone" would stop it reconnecting

    asyncio.run(body())


def test_a_table_replaced_from_another_tab_says_so(lobby):
    async def body():
        ann = await auth.identify(ANN_TOKEN)
        first = lobby.open(ann, rooms.Terms())
        socket = FakeSocket(ANN_TOKEN)
        task = asyncio.create_task(main.play(socket, first.id))
        await settle_down()
        lobby.open(ann, rooms.Terms())
        await settle_down()
        assert socket.types()[-1] == "gone" and socket.closed
        task.cancel()

    asyncio.run(body())


def test_a_table_closed_during_a_slow_send_says_so_too(lobby):
    async def body():
        ann = await auth.identify(ANN_TOKEN)
        room = lobby.open(ann, rooms.Terms())
        socket = FakeSocket(ANN_TOKEN)
        send = socket.send_json

        async def slow(message):
            await asyncio.sleep(0.02)
            await send(message)

        socket.send_json = slow
        task = asyncio.create_task(main.play(socket, room.id))
        await settle_down()
        lobby.remove(room)
        await asyncio.sleep(0.1)
        assert socket.types() == ["state", "gone"]
        task.cancel()

    asyncio.run(body())


def test_tables_whose_owner_left_are_not_offered(lobby):
    async def body():
        room = lobby.open(await auth.identify(ANN_TOKEN), rooms.Terms(time_ms=300_000))
        socket = FakeSocket(ANN_TOKEN)
        task = asyncio.create_task(main.play(socket, room.id))
        await settle_down()
        assert lobby.waiting() == [room]
        socket.inbox.put_nowait(None)
        await task
        assert lobby.waiting() == [room]  # a dropped connection gets a moment to come back
        later = time.monotonic() + 120
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(rooms.time, "monotonic", lambda: later)
            assert lobby.waiting() == []

    asyncio.run(body())


def test_a_rematch_offer_ends_when_its_maker_leaves(lobby):
    async def body():
        ann, bob = await auth.identify(ANN_TOKEN), await auth.identify(BOB_TOKEN)
        room = lobby.open(ann, rooms.Terms(time_ms=60_000))
        lobby.join(bob, room)
        await room.resign(0)
        socket = FakeSocket(ANN_TOKEN)
        task = asyncio.create_task(main.play(socket, room.id))
        await settle_down()
        await room.rematch(0)
        socket.inbox.put_nowait(None)
        await task
        await room.rematch(1)
        assert room.game.over  # not a new game whose clock runs against an empty chair
        room.close()

    asyncio.run(body())


@pytest.mark.parametrize(
    "bad",
    ['{"type":"act","id":"x","at":0}', '{"type":"act","id":Infinity,"at":0}', '{"type":"act"}'],
)
def test_malformed_actions_get_an_error_and_keep_the_connection(api, bad):  # noqa: F811
    room = start_pair(api)
    with api.websocket_connect(f"/ws/{room}") as ann:
        hello(ann, ANN)
        state(ann)
        ann.send_text(bad)
        assert ann.receive_json()["type"] == "error"
        ann.send_json({"type": "ping"})
        assert ann.receive_json()["type"] == "pong"


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("frame", ["[]", "nonsense", "[" * 100_000, b"\x00\xff"])
def test_garbage_only_ends_its_own_connection(api, frame, first):  # noqa: F811
    room = start_pair(api)
    with api.websocket_connect(f"/ws/{room}") as ann:
        if not first:
            hello(ann, ANN)
            state(ann)
        (ann.send_bytes if isinstance(frame, bytes) else ann.send_text)(frame)
        with pytest.raises(WebSocketDisconnect):
            while True:
                ann.receive_json()
    assert not main.lobby.rooms[room].seats[0].sockets


def test_one_player_cannot_pile_up_bot_games(api):  # noqa: F811
    for _ in range(20):
        last = api.post("/api/bot-games", json={"level": "recruit"}, headers=ANN).json()["room"]
    assert len(main.lobby.rooms) <= rooms.MAX_BOT_ROOMS
    assert last in main.lobby.rooms


# ── Hidden cards ─────────────────────────────────────────────────────────────


def test_a_replay_never_shows_the_next_game(monkeypatch):
    async def body():
        room = pair(rooms.Terms())
        await room.resign(0)
        finished = room.game
        frames = Game.view

        def rematch_meanwhile(game, *args, **kwargs):
            if room.game is finished:  # both players accept while the replay is being built
                room.game = Game(first=0)
                room.game.play(0, room.game.legal_actions()[0])
                room.game.play(0, room.game.legal_actions()[0])
            return frames(game, *args, **kwargs)

        monkeypatch.setattr(Game, "view", rematch_meanwhile)
        replay = room.replay(1)
        assert [e["kind"] for e in replay["events"]] == ["resign"]

    asyncio.run(body())


# ── Supabase ─────────────────────────────────────────────────────────────────


class FakeSupabase:
    """Just enough of the profiles table and the sign-in endpoint, over a mock transport."""

    def __init__(self, monkeypatch, *ids):
        self.rows = {i: {} for i in ids}
        self.writes, self.fail = [], lambda request: None
        monkeypatch.setattr(config, "ACCOUNTS_ENABLED", True)
        monkeypatch.setattr(config, "SUPABASE_URL", "http://supabase.invalid")
        monkeypatch.setattr(ratings, "RETRY_DELAYS", (0, 0), raising=False)
        auth._cache.clear()
        client = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: client(**kw, transport=httpx.MockTransport(self.handle)),
        )

    async def handle(self, request):
        await asyncio.sleep(0.001)
        if (failure := self.fail(request)) is not None:
            return failure
        if request.url.path.startswith("/auth"):
            return httpx.Response(200, json={"id": "a"})
        player = request.url.params["id"].removeprefix("eq.")
        if request.method == "PATCH":
            self.writes.append(player)
            self.rows[player].update(json.loads(request.content))
            return httpx.Response(204)
        return httpx.Response(200, json=[self.rows[player]])

    def games(self, player):
        return self.rows[player].get("blitz_games_played", 0)


def test_games_that_finish_together_are_both_counted(monkeypatch):
    base = FakeSupabase(monkeypatch, "a", "b", "c")

    async def body():
        await asyncio.gather(
            ratings.settle(["a", "b"], 0, "blitz"), ratings.settle(["a", "c"], 0, "blitz")
        )

    asyncio.run(body())
    assert (base.games("a"), base.games("b"), base.games("c")) == (2, 1, 1)


def test_a_passing_failure_does_not_lose_the_result(monkeypatch):
    base = FakeSupabase(monkeypatch, "a", "b")
    failures = [httpx.Response(503)]
    base.fail = lambda r: failures.pop() if r.method == "PATCH" and failures else None
    assert asyncio.run(ratings.settle(["a", "b"], 0, "blitz"))
    assert (base.games("a"), base.games("b")) == (1, 1)


def test_a_game_is_never_settled_for_one_player_only(monkeypatch):
    base = FakeSupabase(monkeypatch, "a", "b")
    base.fail = lambda r: (
        httpx.Response(503) if r.method == "PATCH" and r.url.params["id"] == "eq.b" else None
    )
    assert asyncio.run(ratings.settle(["a", "b"], 0, "blitz")) is None
    assert (base.games("a"), base.games("b")) == (0, 0)


def test_closing_a_room_does_not_cancel_its_settlement(monkeypatch):
    base = FakeSupabase(monkeypatch, "a", "b")

    async def body():
        room = pair(rooms.Terms(time_ms=300_000, rated=True))
        await room.resign(0)
        await asyncio.sleep(0)
        room.close()
        await asyncio.sleep(0.1)

    asyncio.run(body())
    assert (base.games("a"), base.games("b")) == (1, 1)


def test_the_server_finishes_settling_before_it_stops(monkeypatch):
    base = FakeSupabase(monkeypatch, "a", "b")

    async def body():
        async with main.lifespan(main.app):
            room = pair(rooms.Terms(time_ms=300_000, rated=True))
            main.lobby.rooms[room.id] = room
            await room.resign(0)
            await asyncio.sleep(0)

    asyncio.run(body())
    assert (base.games("a"), base.games("b")) == (1, 1)


def test_an_unreachable_sign_in_service_is_not_a_failed_login(monkeypatch, lobby):
    base = FakeSupabase(monkeypatch, "a")

    def down(request):
        raise httpx.ConnectError("down")

    with TestClient(main.app) as client:
        for failure in (down, lambda r: httpx.Response(502)):
            base.fail = failure
            headers = {"Authorization": "Bearer real-token"}
            assert client.get("/api/me", headers=headers).status_code == 503

    async def body():
        socket = FakeSocket("real-token")
        await main.play(socket, "any")
        assert socket.closed and socket.types() == []  # so the client tries again

    asyncio.run(body())


def test_a_token_that_cannot_be_a_header_is_refused(monkeypatch):
    FakeSupabase(monkeypatch, "a")
    for token in ("caf\u00e9", "a\nb"):
        with pytest.raises(auth.AuthError):
            asyncio.run(auth.identify(token))
