"""Look at and export the saved games against the computer.

    python -m server.games list --bot-lost
    python -m server.games export lost.jsonl --level general --bot-lost
    python -m server.games bots

An exported line holds one game: ``Game.from_record(line["record"])`` replays it. Players are
numbered; their names and ids are left out.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import sys
from pathlib import Path

from . import computer
from .storage import PAGE, Unavailable, storage

RESULTS = {0: "bot won", 0.5: "draw", 1: "bot lost"}


async def load(level: str | None, bot: str | None, bot_lost: bool) -> list[dict]:
    """The chosen games, oldest first, without anything that identifies the player."""
    rows: dict[str, dict] = {}  # by id, as a game saved meanwhile shifts the pages
    for page in itertools.count():
        batch = await storage().games(page * PAGE)
        rows |= {row["id"]: row for row in batch}
        if len(batch) < PAGE:
            break
    numbers: dict[str, int] = {}
    games = []
    for row in reversed(rows.values()):
        number = numbers.setdefault(row["player_id"], len(numbers) + 1)
        if (level and row["level"] != level) or (bot and row["bot"] != bot):
            continue
        if bot_lost and row["score"] != 1:
            continue
        games.append(
            {
                "played_at": row["played_at"],
                "player": number,
                "player_rating": round(row["rating_before"]),
                "level": row["level"],
                "bot": row["bot"],
                "bot_seat": 1 - row["seat"],
                "result": RESULTS[row["score"]],
                "ending": row["ending"],
                "record": row["record"],
            }
        )
    return games


def print_games(games: list[dict]) -> None:
    for g in games:
        moves = len(g["record"]["actions"])
        print(
            f"{g['played_at'][:16]}  {g['bot']:<17}  player {g['player']} ({g['player_rating']})  "
            f"{g['result']:<8}  {g['ending']}, {moves} actions"
        )
    print(f"Games: {len(games)}")


async def print_bots() -> None:
    for name, row in sorted((await computer.estimates()).items()):
        shown = computer.shown_bot(row)
        text = f"{shown['rating']} ± {shown['margin']}" if shown else "not known yet"
        print(f"{name:<17}  {text}; games against people: {row['games']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("bots", help="the estimated rating of every version of the bots")
    for name in ("list", "export"):
        command = commands.add_parser(name)
        command.add_argument("--level", choices=sorted(computer.LEVELS))
        command.add_argument("--bot", help="one version, such as general-1f3a9c20")
        command.add_argument("--bot-lost", action="store_true", help="only games the bot lost")
        if name == "export":
            command.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "bots":
            asyncio.run(print_bots())
            return
        games = asyncio.run(load(args.level, args.bot, args.bot_lost))
    except Unavailable as error:
        sys.exit(f"The saved games can't be read: {error}")
    if args.command == "list":
        print_games(games)
    else:
        args.file.write_text("".join(json.dumps(g) + "\n" for g in games))
        print(f"Wrote {len(games)} games to {args.file}")


if __name__ == "__main__":
    main()
