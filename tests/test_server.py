import asyncio
import itertools
import time

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from battleline import Game, IllegalAction  # noqa: E402
from battleline.ai.bot import Bot  # noqa: E402
from battleline.cards import N_CARDS  # noqa: E402
from server import auth, config, main, ratings, review, rooms  # noqa: E402
from server.auth import User  # noqa: E402
from server.review import Review  # noqa: E402

ANN = {"Authorization": "Bearer guest:" + "a" * 32, "X-Guest-Name": "Ann"}
BOB = {"Authorization": "Bearer guest:" + "b" * 32, "X-Guest-Name": "Bob"}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(config, "ACCOUNTS_ENABLED", False)
    monkeypatch.setattr(rooms, "BOT_DELAY", (0, 0))
    main.lobby.rooms.clear()
    with TestClient(main.app) as client:
        yield client


def hello(socket, headers):
    token = headers["Authorization"].removeprefix("Bearer ")
    socket.send_json({"type": "hello", "token": token, "name": headers["X-Guest-Name"]})


def state(socket):
    while (message := socket.receive_json())["type"] != "state":
        pass
    return message


def start_pair(api, **terms):
    room = api.post("/api/tables", json=terms, headers=ANN).json()["room"]
    assert api.post(f"/api/tables/{room}/join", headers=BOB).status_code == 200
    return room


def test_requests_need_a_token(api):
    assert api.get("/api/me").status_code == 401
    # A bare player id, which other players can see, must not work as a login.
    assert api.get("/api/me", headers={"Authorization": "Bearer some-uuid"}).status_code == 401
    assert api.get("/api/me", headers={"Authorization": "Bearer guest:short"}).status_code == 401


def test_open_and_join_a_table(api):
    room = api.post("/api/tables", json={"time_ms": 300_000}, headers=ANN).json()["room"]
    listed = api.get("/api/tables").json()
    assert [(t["creator"], t["category"]) for t in listed] == [("Ann", "blitz")]
    assert api.post(f"/api/tables/{room}/join", headers=ANN).status_code == 400
    assert api.post(f"/api/tables/{room}/join", headers=BOB).status_code == 200
    assert api.get("/api/tables").json() == []
    assert api.get("/api/me", headers=BOB).json()["room"] == {"id": room, "status": "playing"}


def test_guests_cannot_play_rated(api):
    body = {"time_ms": 300_000, "rated": True}
    assert api.post("/api/tables", json=body, headers=ANN).status_code == 403


def test_strangers_cannot_open_a_game(api):
    room = start_pair(api)
    eve = {"Authorization": "Bearer guest:" + "e" * 32, "X-Guest-Name": "Eve"}
    with api.websocket_connect(f"/ws/{room}") as socket:
        hello(socket, eve)
        assert socket.receive_json()["type"] == "gone"
    assert api.get(f"/api/rooms/{room}/replay", headers=eve).status_code == 403


def test_two_players_take_turns_over_sockets(api):
    room = start_pair(api)
    with (
        api.websocket_connect(f"/ws/{room}") as ann,
        api.websocket_connect(f"/ws/{room}") as bob,
    ):
        hello(ann, ANN)
        first = state(ann)
        hello(bob, BOB)
        views = {"ann": state(ann), "bob": state(bob)}
        assert first["names"] == {"me": "Ann", "opp": "Bob"}
        assert "opp_cards" not in views["ann"]["view"]
        mover, other = (ann, bob) if views["ann"]["view"]["turn"] == "me" else (bob, ann)
        now = views["ann"] if mover is ann else views["bob"]
        waiting = views["bob"] if mover is ann else views["ann"]
        assert waiting["view"]["legal"] == []

        other.send_json({"type": "act", "id": now["view"]["legal"][0]["id"], "at": now["at"]})
        assert other.receive_json()["type"] == "error"

        mover.send_json({"type": "act", "id": now["view"]["legal"][0]["id"], "at": now["at"]})
        after = state(mover)
        assert after["at"] == 1 and after["view"]["phase"] == "draw"
        mover.send_json({"type": "act", "id": after["view"]["legal"][0]["id"], "at": 0})
        assert mover.receive_json()["type"] == "error"  # a click on an outdated view

        mover.send_json({"type": "resign"})
        end = state(mover)
        assert end["status"] == "over" and end["view"]["winner"] == "opp"
        assert end["points"] == {"me": 0, "opp": 5}
        mover.send_json({"type": "rematch"})
        state(mover)
        other.send_json({"type": "rematch"})
        while (again := state(other)).get("game_number") != 2:
            pass
        assert again["view"]["turn"] == "me"  # the winner starts the next game


def test_a_whole_game_against_a_bot_and_its_replay(api):
    room = api.post("/api/bot-games", json={"level": "recruit"}, headers=ANN).json()["room"]
    with api.websocket_connect(f"/ws/{room}") as ann:
        hello(ann, ANN)
        message = state(ann)
        assert api.get(f"/api/rooms/{room}/replay", headers=ANN).status_code == 409
        sent = -1
        while message["status"] == "playing":
            legal = message["view"]["legal"]
            if legal and message["at"] > sent:
                sent = message["at"]
                claims = [a for a in legal if a["kind"] == "claim"]
                ann.send_json({"type": "act", "id": (claims or legal)[0]["id"], "at": sent})
            message = state(ann)
    replay = api.get(f"/api/rooms/{room}/replay", headers=ANN).json()
    players = [e["by"] for e in replay["events"]]
    turns = 1 + sum(a != b for a, b in itertools.pairwise(players))
    assert len(replay["frames"]) == turns + 1
    assert len(replay["frames"][0]["opp_cards"]) == 7
    assert replay["frames"][-1]["winner"] == message["view"]["winner"]


def test_a_finished_game_can_be_reviewed(api):
    room = api.post("/api/bot-games", json={"level": "recruit"}, headers=ANN).json()["room"]
    url = f"/api/rooms/{room}/review"
    with api.websocket_connect(f"/ws/{room}") as ann:
        hello(ann, ANN)
        now = state(ann)
        while not now["view"]["legal"]:
            now = state(ann)
        assert api.get(url, headers=ANN).status_code == 409  # no help during the game
        ann.send_json({"type": "act", "id": now["view"]["legal"][0]["id"], "at": now["at"]})
        while state(ann)["at"] == now["at"]:
            pass
        ann.send_json({"type": "resign"})
        while (now := state(ann))["status"] != "over":
            pass
    assert api.get(url, headers=BOB).status_code == 403
    deadline = time.monotonic() + 120
    while (found := api.get(url, headers=ANN).json())["progress"] < 1:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    frames = api.get(f"/api/rooms/{room}/replay", headers=ANN).json()["frames"]
    assert len(found["chances"]) == len(frames)
    assert found["chances"][-1] == 0  # resigned
    assert any(move["by"] == "me" for move in found["moves"])
    assert abs(found["deal_luck"]) < 0.5
    events = api.get(f"/api/rooms/{room}/replay", headers=ANN).json()["events"]
    drawn = [i for i, event in enumerate(events) if event["kind"] == "draw"]
    assert [draw["event"] for draw in found["draws"]] == drawn


def finish(job):
    deadline = time.monotonic() + 120
    while (seen := job.seen_by(0))["progress"] < 1:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return seen


def test_analysis_as_a_game_is_played_matches_analysis_afterwards():
    game, bot = Game(order=list(range(N_CARDS))), Bot("recruit", seed=1)
    during = Review(game)
    for turn in range(10):
        game.play(game.turn, bot.choose(game))
        during.follow()
        if turn == 5:
            assert len(finish(during)["moves"]) > 1  # it does not wait for the end
    game.forfeit(game.turn)
    during.follow()
    during.follow()  # nothing new
    assert finish(during) == finish(Review(game))
    assert during.seen_by(0)["chances"][-1] in (0, 1)


def test_the_best_draw_is_worth_what_the_card_played_was():
    game, bot = Game(order=list(range(N_CARDS))), Bot("recruit", seed=2)
    while len(game.actions) < 12:
        game.play(game.turn, bot.choose(game))
    moves = finish(Review(game))["moves"]
    pairs = [(a, b) for a, b in itertools.pairwise(moves) if a["turn"] == b["turn"]]
    assert len(pairs) > 3
    for play, draw in pairs:
        assert draw["chance"] == pytest.approx(play["chance"] - play["loss"], abs=0.0011)


def test_analysis_stands_still_while_a_bot_thinks(monkeypatch):
    monkeypatch.setattr(review, "STAND_STILL", 60)
    game, bot = Game(order=list(range(N_CARDS))), Bot("recruit", seed=1)
    with review.bot_thinking():
        with review.bot_thinking():
            game.play(0, bot.choose(game))
            under_way = Review(game)
        time.sleep(0.3)
        assert under_way.seen_by(0)["moves"] == []
    assert finish(under_way)["moves"]


def run_room(terms, scenario):
    async def body():
        room = rooms.Room(User("a", "Ann", False), terms)
        room.seats.append(rooms.Seat(User("b", "Bob", False)))
        room.start(first=0)
        await scenario(room)
        room.close()

    asyncio.run(body())


def test_running_out_of_time_loses():
    async def scenario(room):
        await asyncio.sleep(0.08)
        assert room.game.winner == 1
        assert room.game.events[-1].kind == "timeout"

    run_room(rooms.Terms(time_ms=40), scenario)


def test_increment_is_added_once_per_turn():
    async def scenario(room):
        plays = room.game.view(0)["legal"]
        await room.act(0, plays[0]["id"], 0)
        assert room.seats[0].remaining_ms == 60_000  # still the same turn: a card is to be drawn
        await room.act(0, room.game.view(0)["legal"][-1]["id"], 1)
        assert room.game.turn == 1
        assert 64_000 < room.seats[0].remaining_ms <= 65_000

    run_room(rooms.Terms(time_ms=60_000, increment_ms=5_000), scenario)


def test_rated_games_settle_once_with_both_ids(monkeypatch):
    calls = []

    async def settle(ids, winner, category):
        calls.append((ids, winner, category))
        return [{"before": {}, "after": {}}] * 2

    monkeypatch.setattr(ratings, "settle", settle)

    async def scenario(room):
        await room.resign(0)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert calls == [(["a", "b"], 1, "blitz")]
        with pytest.raises(IllegalAction):
            await room.resign(1)

    run_room(rooms.Terms(time_ms=400_000, rated=True), scenario)


def test_abandoned_rooms_are_swept(monkeypatch):
    async def scenario(room):
        assert not room.stale()
        room.touched = time.monotonic() - rooms.KEEP_ABANDONED - 1
        assert room.stale()

    run_room(rooms.Terms(), scenario)


def test_names_are_cleaned():
    assert auth.clean_name("  a\n\tb  ", "x") == "ab"
    assert auth.clean_name("", "Guest") == "Guest"
    assert len(auth.clean_name("z" * 99, "x")) == 20


@pytest.mark.parametrize(
    ("ms", "category"), [(None, None), (120_000, "bullet"), (300_000, "blitz"), (600_000, "rapid")]
)
def test_time_categories(ms, category):
    assert ratings.category_for(ms) == category


def test_history_shows_only_what_the_player_saw(api):
    """Every earlier position must equal the one the server sent when it was current."""
    from battleline.ai.bot import Bot

    async def run():
        room = rooms.Room(User("a", "Ann", True), rooms.Terms())
        room.seats.append(rooms.Seat(User("b", "Bob", True)))
        room.start()
        bots = [Bot("recruit", 1), Bot("recruit", 2)]
        seen, by = [[], []], None
        while len(room.game.actions) < 60:
            turn = room.game.turn
            if turn != by:
                for me in (0, 1):
                    seen[me].append(room.message(me)["view"] | {"legal": []})
                by = turn
            await room.act(turn, bots[turn].choose(room.game), len(room.game.actions))
        assert not room.game.over
        for me in (0, 1):
            history = room.history(me)
            assert history["game_number"] == room.message(me)["game_number"]
            assert history["frames"] == seen[me]
            assert all("opp_cards" not in frame for frame in history["frames"])
            assert "opp_cards" not in room.message(me)["view"]

        # Afterwards both hands are open. The resignation is an entry of its own, after a turn
        # that may have been cut short.
        await room.resign(1 - by)
        for me in (0, 1):
            frames = room.history(me)["frames"]
            assert len(frames) == len(seen[me]) + 1
            for frame, before in zip(frames, seen[me], strict=False):
                assert frame == before | {"opp_cards": frame["opp_cards"]}
            other = room.message(1 - me)["view"]
            assert room.message(me)["view"]["opp_cards"] == other["hand"]

    asyncio.run(run())


def test_strangers_cannot_look_back(api):
    room = start_pair(api)
    eve = {"Authorization": "Bearer guest:" + "e" * 32, "X-Guest-Name": "Eve"}
    assert api.get(f"/api/rooms/{room}/history", headers=eve).status_code == 403
    assert api.get(f"/api/rooms/{room}/history", headers=ANN).json()["frames"] == []
