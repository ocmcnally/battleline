# Ratings

Two kinds, kept apart:

| Rating | Counts | Kept in |
| --- | --- | --- |
| Bullet, blitz, rapid | Rated games between two signed-in people, by clock | `profiles` in Supabase |
| Against the computer | Every game against a bot, with or without a clock | `computer_ratings` and `computer_games`, in Supabase or a local file |

Keeping them apart means that nobody can raise their rating among people by beating Recruit, and
that bot games need no clock.

## The scale

The numbers are on the Elo scale: 200 points more means scoring about 76%, 400 points about 91%.
Players start at 1500. Underneath is Glicko-2 (`server/glicko2.py`), which also tracks how sure it
is of a rating. New players move fast and settle down, which suits people who play a few games;
plain Elo would need dozens. A `?` marks fewer than ten games.

A rating only means something next to the others in the same list. A 1700 against the computer is
not a 1700 at blitz, and neither is a chess rating.

## The bots' ratings

`python -m training.rate_bots` lets the bots play each other and fits ratings to the results. That
alone shows **only how far apart the bots are**. To get numbers, Recruit is called 1200. This is a
choice: moving it moves every bot by the same amount. Recruit is the anchor because its rules of
thumb don't change when the network does, and its rating never moves.

| Bot | From bot games alone (95% range) | As the server starts out |
| --- | --- | --- |
| Recruit | 1200 by definition | 1200 |
| Veteran | 1801 ± 27, from 6,000 games | 1800 ± 210 |
| General, with numba | 2023 ± 42, from 1,200 games | 2020 ± 210 |
| General, without numba | 1825 ± 53, from 400 games | 1820 ± 210 |

Earlier versions of General with numba were 1872 ± 39, and 1965 ± 39 once it trusted its search more
(`TAU` in `battleline/ai/search.py`). Since then it also takes certain wins, tries more actions and
limits what the network's preference counts for. Without numba nothing changed but the hash: both
versions made the same 140 decisions in two games, so the rating was copied. The computer was busy with other work during these games, which can hold
back a search that has a time limit.

A gap between bots needn't be the same against people, so the server starts with a further
uncertainty of 100 points (one standard deviation, `TRANSFER`). That figure is a judgment, not a
measurement.

Every game a person plays then counts as evidence about both sides. The player's rating moves
by Glicko-2. The bots' ratings are worked out afresh from all the games people have played, fitting
every player and bot together (`server/estimate.py`). That is deliberate: if one person plays
General 200 times, Glicko-2 would call both ratings precise, although the games only show the gap
between the two. The joint fit leaves General's range wide until its opponents are themselves
pinned down, by games against Recruit or by being many.

**What the ± means:** the true value should lie in that range 19 times out of 20, if the model
holds. It assumes people don't improve between games, so treat it as a lower limit. Bot ratings are
rounded to tens, and one that is vaguer than ±400 is not shown.

`python -m server.games bots` prints the current estimate for every version.

### Versions

A bot is identified by its level and a hash, such as `general-41ba20e2` (`server/bots.py`). The hash
covers the weights, the temperature, the search settings and whether numba is there, or for Recruit
the source of its rules of thumb. New weights therefore start a new entry, with no rating until
`rate_bots` has run (`--level general` measures one bot against the others; it saves to `server/bot_ratings.json`, which belongs in the commit) or enough
people have played it. Other code changes, such as to `features.py`, are not noticed.

If `heuristic.py` changes, Recruit is a different anchor and the whole scale starts again.

## What counts

- **Every game against the computer counts**, also with the Advanced Rule. There is no unrated mode.
- **Resigning or running out of time** is a loss.
- **Leaving** costs nothing at first. The game waits, and the home page offers the way back. After 24
  hours without a move it is lost. A dropped connection is therefore harmless, and closing the tab
  only postpones the loss. Someone with five unfinished games who starts a sixth loses the oldest.
- **Leaving before playing a card** doesn't count, so that a wrong click on the home page is free.
  This lets a patient player throw away bad opening hands; we accept that.
- **If the server stops**, unfinished games disappear and count for nobody, as they live in memory.
  A bot that hangs doesn't win either.

## Storage

`server/storage.py` has one small interface and two versions of it. Without Supabase settings it is a
SQLite file, `data/battleline.sqlite3` (set `DATA_FILE` to move it). Guests are known by a hash of
the secret their browser keeps; the secret is never stored. Clearing the browser's data loses the
rating, and signing in starts a new one.

With Supabase, run `supabase/migrations/20261230000000_computer_ratings.sql` first. Until then games
work and no computer ratings appear. The migration also stops players from changing their own rating
in `profiles`. Guests are rated there too but not listed in the ranking, since anyone can be any
number of guests. For the same reason, someone determined could push a bot's estimate around.

## Saved games

Every finished game against a bot is kept with its record, level, version, result and time.

```sh
python -m server.games list --bot-lost
python -m server.games export lost.jsonl --level general --bot-lost
```

Each exported line is one game: `Game.from_record(line["record"])` replays it, and `bot_seat` says
which side the bot had. Players are numbered. Names, ids and tokens are left out. An `ending` of
`resign`, `timeout` or `abandon` means the last position was not played out.
