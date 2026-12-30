"""Ratings against the computer: the fit, both storages, and what counts as a game."""

import asyncio
import json
import math
import sqlite3
import time

import pytest

pytest.importorskip("fastapi")

import httpx  # noqa: E402

from battleline import Game  # noqa: E402
from server import auth, bots, computer, config, games, main, ratings, rooms, storage  # noqa: E402
from server.auth import User  # noqa: E402
from server.estimate import NEWCOMER, fit  # noqa: E402
from server.glicko2 import update  # noqa: E402
from tests.test_server import ANN, BOB, api, hello, state  # noqa: E402, F401

GUEST = User("guest-1", "Ann", True)
GENERAL = bots.identity("general")


# ── The maths ────────────────────────────────────────────────────────────────


def test_glicko2_matches_the_published_example():
    # Glickman's example has three games in one period; played one by one they end up close by.
    row = (1500.0, 200.0, 0.06)
    for opponent in ((1400, 30, 1), (1550, 100, 0), (1700, 300, 0)):
        row = update(*row, *opponent)
    assert row[0] == pytest.approx(1464, abs=5) and row[1] == pytest.approx(152, abs=3)


def test_fit_finds_the_gap_the_results_imply():
    fitted = fit([("a", "b", 750, 1000)], {"a": (1500, 2000), "b": (1200, 0)})
    assert fitted["b"] == (pytest.approx(1200), 0)
    assert fitted["a"][0] == pytest.approx(1200 + 400 * math.log10(3), abs=1)
    # The error of a proportion, in Elo: 1 / (k sqrt(n p (1 - p)))
    error = 400 / math.log(10) / math.sqrt(1000 * 0.75 * 0.25)
    assert fitted["a"][1] == pytest.approx(error, rel=0.01)


def test_fit_agrees_with_a_dense_solution():
    """Newcomers are solved for separately; the answer must be as if they weren't."""
    results = [("x", "a", 3, 4), ("x", "b", 1, 5), ("y", "b", 2, 2), ("a", "b", 6, 10)]
    priors = {"a": (1700, 100), "b": (1500, 150)}
    everyone = fit(results, priors | {"x": NEWCOMER, "y": NEWCOMER})
    for name, value in fit(results, priors).items():
        assert value == pytest.approx(everyone[name], abs=0.01)


def test_one_opponent_cannot_make_a_bots_rating_precise():
    """Many games with one person show the gap between the two, not where they both stand."""
    priors = {"anchor": (1200, 0), "bot": (1600, 100)}
    alone = fit([("me", "bot", 100, 200)], priors)["bot"][1]
    tied = fit([("me", "bot", 100, 200), ("me", "anchor", 45, 50)], priors)["bot"][1]
    assert 90 < alone < 100
    assert tied < 70


def test_fit_survives_one_sided_and_missing_results():
    assert fit([], {"a": (1500, 100)}) == {"a": (1500, 100)}
    rating, error = fit([("me", "a", 50, 50)], {"a": (1500, 100)})["a"]
    assert 1200 < rating < 1500 and 0 < error < 100


# ── Bots ─────────────────────────────────────────────────────────────────────


def test_a_bots_identity_follows_its_weights(tmp_path, monkeypatch):
    before = {level: bots.identity(level) for level in computer.LEVELS}
    assert len(set(before.values())) == 3
    for name in ("policy.npz", "heuristic.py"):
        (tmp_path / name).write_bytes((bots.FILES / name).read_bytes())
    if (bots.FILES / "value.npz").exists():
        (tmp_path / "value.npz").write_bytes((bots.FILES / "value.npz").read_bytes())
    monkeypatch.setattr(bots, "FILES", tmp_path)
    fresh = bots.identity.__wrapped__
    assert fresh("general") == before["general"]
    with (tmp_path / "policy.npz").open("ab") as file:
        file.write(b"new")
    assert fresh("general") != before["general"]
    assert fresh("veteran") != before["veteran"]
    assert fresh("recruit") == before["recruit"]


def test_a_new_network_does_not_inherit_a_rating(monkeypatch):
    monkeypatch.setattr(computer, "identity", lambda level: f"{level}-new")
    shown = asyncio.run(computer.current_bots())
    assert shown == {"recruit": None, "veteran": None, "general": None}


def test_measured_bots_are_shown_with_an_honest_range(monkeypatch, tmp_path):
    file = tmp_path / "measured.json"
    measured = {
        bots.identity("recruit"): {"rating": 1200, "error": 0, "games": 9},
        GENERAL: {"rating": 1613, "error": 20, "games": 9},
    }
    file.write_text(json.dumps({"anchor": bots.identity("recruit"), "bots": measured}))
    monkeypatch.setattr(computer, "MEASURED", file)
    shown = asyncio.run(computer.current_bots())
    assert shown["recruit"]["rating"] == 1200 and shown["recruit"]["margin"] == 0
    assert shown["general"]["rating"] == 1610
    assert shown["general"]["margin"] >= 200  # more than the 40 that the bots' own games suggest


# ── Both storages ────────────────────────────────────────────────────────────


class FakeSupabase:
    """The two tables and two functions of the migration, over a mock transport."""

    def __init__(self, monkeypatch, migrated=True):
        self.players, self.saved, self.migrated = {}, {}, migrated
        self.lose_replies = 0
        monkeypatch.setattr(config, "ACCOUNTS_ENABLED", True)
        monkeypatch.setattr(config, "SUPABASE_URL", "http://supabase.invalid")
        monkeypatch.setattr(ratings, "RETRY_DELAYS", (0, 0))
        auth._cache.clear()
        client = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: client(**kw, transport=httpx.MockTransport(self.handle)),
        )

    async def handle(self, request):
        await asyncio.sleep(0.001)
        if not self.migrated:
            return httpx.Response(404, json={"code": "PGRST205"})
        reply = getattr(self, request.url.path.rsplit("/", 1)[1])(request)
        if self.lose_replies and request.method == "POST":
            self.lose_replies -= 1
            raise httpx.ReadTimeout("lost")
        return httpx.Response(200, json=reply)

    def save_computer_game(self, request):
        body = json.loads(request.content)
        game, player = body["game"], body["player"]
        if game["id"] in self.saved:
            return True
        if self.players.get(player["player_id"], {"games": 0})["games"] != body["seen"]:
            return False
        self.saved[game["id"]] = game
        self.players[player["player_id"]] = player
        return True

    def computer_results(self, request):
        return [[g["player_id"], g["bot"], g["score"], 1] for g in self.saved.values()]

    def computer_ratings(self, request):
        wanted = request.url.params["player_id"]
        if wanted.startswith("eq."):
            return [p for i, p in self.players.items() if i == wanted.removeprefix("eq.")]
        assert wanted == "not.like.guest-*"
        return [p for i, p in self.players.items() if not i.startswith("guest-")]

    def computer_games(self, request):
        first, n = int(request.url.params["offset"]), int(request.url.params["limit"])
        return list(self.saved.values())[::-1][first : first + n]


@pytest.fixture(params=["sqlite", "supabase"])
def store(request, monkeypatch):
    if request.param == "supabase":
        FakeSupabase(monkeypatch)
    else:
        monkeypatch.setattr(config, "ACCOUNTS_ENABLED", False)
    return storage.storage()


def finished(loser: int) -> Game:
    game = Game()
    game.play(0, game.legal_actions()[0])
    game.forfeit(loser)
    return game


async def settle(name, user=GUEST, loser=1, level="general"):
    return await computer.settle(name, user, level, bots.identity(level), 0, finished(loser))


def test_a_win_raises_the_player_and_lowers_the_bot(store):
    async def body():
        before = (await computer.estimates())[GENERAL]
        change = await settle("g1")
        assert change["before"]["rating"] == 1500 < change["after"]["rating"]
        assert change["after"] == await computer.player("guest-1")
        after = (await computer.estimates())[GENERAL]
        assert after["rating"] < before["rating"] and after["games"] == 1

    asyncio.run(body())


def test_games_that_finish_together_all_count(store):
    async def body():
        await asyncio.gather(*(settle(f"g{i}", loser=i % 2) for i in range(6)))
        assert (await computer.player("guest-1"))["games"] == 6
        assert (await computer.estimates())[GENERAL]["games"] == 6
        assert len(await store.games(0)) == 6

    asyncio.run(body())


def test_a_rating_worked_out_from_old_news_is_refused(store):
    async def body():
        await settle("g1")
        [game] = await store.games(0)
        player = {"player_id": "guest-1", "name": "Ann", **computer.NEW_PLAYER}
        assert await store.save(game | {"id": "g2"}, player, 0) is False
        assert await store.save(game, player, 0) is True  # saved before; nothing changes
        assert (await computer.player("guest-1"))["games"] == 1

    asyncio.run(body())


def test_another_process_getting_in_first_is_not_lost(store, monkeypatch):
    async def body():
        kind, save, others = type(store), type(store).save, []

        async def interrupted(self, game, player, seen):
            if not others:
                others.append(1)
                rival = player | {"rating": 1400, "games": seen + 1}
                assert await save(self, game | {"id": "rival"}, rival, seen)
            return await save(self, game, player, seen)

        monkeypatch.setattr(kind, "save", interrupted)
        change = await settle("g1")
        assert change["before"]["rating"] == 1400 and change["after"]["games"] == 2

    asyncio.run(body())


def test_a_lost_reply_does_not_count_a_game_twice(monkeypatch):
    base = FakeSupabase(monkeypatch)

    async def body():
        base.lose_replies = 0
        await computer.estimates()
        save = storage.SupabaseStorage.save

        async def flaky(self, *args):
            base.lose_replies = 1
            return await save(self, *args)

        monkeypatch.setattr(storage.SupabaseStorage, "save", flaky)
        assert await settle("g1")
        assert base.players["guest-1"]["games"] == 1

    asyncio.run(body())


def test_without_the_migration_there_are_simply_no_ratings(monkeypatch, api):  # noqa: F811
    FakeSupabase(monkeypatch, migrated=False)
    assert api.get("/api/ratings", headers=ANN).json() == {"me": None, "bots": {}}
    assert api.get("/api/ranking", headers=ANN).status_code == 503
    room = api.post("/api/bot-games", json={"level": "recruit"}, headers=ANN).json()["room"]
    with api.websocket_connect(f"/ws/{room}") as ann:
        hello(ann, ANN)
        assert state(ann)["ratings"] == {"me": None, "opp": None}
        ann.send_json({"type": "resign"})
        while (message := state(ann))["status"] != "over":
            pass
        assert message["view"]["winner"] == "opp" and message["rating_changes"] is None


def test_an_unusable_file_leaves_the_game_playable(monkeypatch, tmp_path):
    (tmp_path / "bad").write_text("not a database, but long enough to look at" * 9)
    monkeypatch.setattr(config, "DATA_FILE", tmp_path / "bad")
    assert asyncio.run(settle("g1")) is None


def test_guests_are_listed_only_where_there_are_no_accounts(monkeypatch, api):  # noqa: F811
    asyncio.run(settle("g1"))
    names = lambda: [r["name"] for r in api.get("/api/ranking", headers=ANN).json()]  # noqa: E731
    assert "Ann" in names()
    FakeSupabase(monkeypatch)
    asyncio.run(settle("g1"))
    asyncio.run(settle("g2", User("uuid", "Zoe", False)))
    assert "Zoe" in names() and "Ann" not in names()


# ── Through the server ───────────────────────────────────────────────────────


def resign_against(api, level="recruit", headers=ANN):  # noqa: F811
    room = api.post("/api/bot-games", json={"level": level}, headers=headers).json()["room"]
    with api.websocket_connect(f"/ws/{room}") as socket:
        hello(socket, headers)
        state(socket)
        socket.send_json({"type": "resign"})
        while not (message := state(socket)).get("rating_changes"):
            pass
    return message


def test_a_guests_rating_survives_a_restart(api):  # noqa: F811
    message = resign_against(api)
    change = message["rating_changes"]["me"]
    assert change["after"]["rating"] < 1500 and message["rating_changes"]["opp"] is None
    assert message["ratings"]["me"] == change["after"]
    main.lobby.rooms.clear()
    with type(api)(main.app) as again:
        assert again.get("/api/ratings", headers=ANN).json()["me"] == change["after"]
        assert again.get("/api/ratings", headers=BOB).json()["me"] is None


def test_the_file_holds_no_secret(api):  # noqa: F811
    resign_against(api)
    with sqlite3.connect(config.DATA_FILE) as db:
        dump = "\n".join(db.iterdump())
    assert "guest-" in dump and "a" * 32 not in dump


def test_exports_name_nobody(api, capsys, tmp_path, monkeypatch):  # noqa: F811
    resign_against(api)
    resign_against(api, headers=BOB)
    asyncio.run(settle("won"))
    file = tmp_path / "out.jsonl"
    monkeypatch.setattr("sys.argv", ["games", "export", str(file)])
    games.main()
    text = file.read_text()
    lines = [json.loads(line) for line in text.splitlines()]
    assert len(lines) == 3 and {g["player"] for g in lines} == {1, 2, 3}
    assert not any(word in text for word in ("Ann", "Bob", "guest-", "a" * 32))
    for line in lines:
        game = Game.from_record(line["record"])
        assert game.over and (game.winner != line["bot_seat"]) == (line["result"] == "bot lost")
    monkeypatch.setattr("sys.argv", ["games", "list", "--bot-lost"])
    games.main()
    assert capsys.readouterr().out.strip().endswith("Games: 1")
    monkeypatch.setattr("sys.argv", ["games", "bots"])
    games.main()
    assert GENERAL in capsys.readouterr().out


# ── Leaving ──────────────────────────────────────────────────────────────────


def with_bot_game(scenario, monkeypatch, plays=True):
    """Run ``scenario(lobby, room)`` in a game where it is the player's turn."""
    monkeypatch.setattr(rooms, "BOT_DELAY", (0, 0))

    async def body():
        lobby = rooms.Lobby()
        room = lobby.open_with_bot(GUEST, rooms.Terms(), "recruit")
        while plays and not room.at_stake or room.game.turn != 0:
            if room.game.turn == 0:
                await room.act(0, room.game.legal_actions()[0], len(room.game.actions))
            await asyncio.sleep(0.001)
        await scenario(lobby, room)
        if rooms.settlements:
            await asyncio.wait(rooms.settlements)
        for open_room in list(lobby.rooms.values()):
            lobby.remove(open_room)
        return await computer.player(GUEST.id), await storage.storage().games(0)

    return asyncio.run(body())


def wait_for(room, seconds):
    room.touched = time.monotonic() - seconds


def test_a_game_left_for_a_day_is_lost(monkeypatch):
    async def scenario(lobby, room):
        wait_for(room, rooms.BOT_GAME_WAITS + 1)
        lobby.sweep()
        assert room.game.winner == 1 and room.id in lobby.rooms

    player, [game] = with_bot_game(scenario, monkeypatch)
    assert player["games"] == 1 and player["rating"] < 1500
    assert (game["score"], game["ending"]) == (0, "abandon")


def test_a_dropped_connection_costs_nothing(monkeypatch):
    async def scenario(lobby, room):
        wait_for(room, rooms.BOT_GAME_WAITS - 60)
        lobby.sweep()
        assert room.status == "playing" and lobby.active_for(GUEST.id) is room

    assert with_bot_game(scenario, monkeypatch) == (None, [])


def test_a_game_left_before_playing_a_card_does_not_count(monkeypatch):
    async def scenario(lobby, room):
        wait_for(room, rooms.BOT_GAME_WAITS + 1)
        lobby.sweep()
        assert room.id not in lobby.rooms

    assert with_bot_game(scenario, monkeypatch, plays=False) == (None, [])


def test_a_bot_that_hangs_does_not_beat_anyone(monkeypatch):
    async def scenario(lobby, room):
        monkeypatch.setattr(rooms, "BOT_DELAY", (60, 60))
        while room.game.turn == 0:
            await room.act(0, room.game.legal_actions()[0], len(room.game.actions))
        wait_for(room, rooms.BOT_GAME_WAITS + 1)
        lobby.sweep()
        assert room.id not in lobby.rooms

    assert with_bot_game(scenario, monkeypatch) == (None, [])


def test_starting_many_games_is_no_way_out_of_a_loss(monkeypatch):
    async def scenario(lobby, room):
        for _ in range(rooms.MAX_BOT_ROOMS):
            other = lobby.open_with_bot(GUEST, rooms.Terms(), "recruit")
        assert room.id in lobby.rooms  # games without a card played go first
        for r in lobby.rooms.values():
            if r.game.turn == 0 and r is not room:
                await r.act(0, r.game.legal_actions()[0], len(r.game.actions))
        while any(not r.at_stake for r in lobby.rooms.values()):
            for r in lobby.rooms.values():
                if r.game.turn == 0 and not r.at_stake:
                    await r.act(0, r.game.legal_actions()[0], len(r.game.actions))
            await asyncio.sleep(0.001)
        lobby.open_with_bot(GUEST, rooms.Terms(), "recruit")
        assert room.id not in lobby.rooms and other.id in lobby.rooms

    player, [game] = with_bot_game(scenario, monkeypatch)
    assert player["games"] == 1 and game["ending"] == "abandon"


def test_stopping_the_server_is_nobodys_loss(monkeypatch):
    async def scenario(lobby, room):
        lobby.remove(room)

    assert with_bot_game(scenario, monkeypatch) == (None, [])


def test_a_rematch_shows_the_rating_after_the_last_game(monkeypatch):
    async def scenario(lobby, room):
        await room.resign(0)
        await room.rematch(0)  # before the first game has been saved
        while room.seats[0].rating is None:
            await asyncio.sleep(0.001)
        assert room.game_number == 2 and room.seats[0].rating["games"] == 1

    player, saved = with_bot_game(scenario, monkeypatch)
    assert player["games"] == 1 and [g["ending"] for g in saved] == ["resign"]
