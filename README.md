# Battle Line

Reiner Knizia's two-player card game, online: play a person, or a computer opponent that taught
itself. Rules follow the GMT Games rulebook; see [docs/RULES.md](docs/RULES.md), including the few
places where the rulebook is silent and we had to pick a reading.

## Run it

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements-server.txt
.venv/bin/uvicorn server.main:app --reload        # API on :8000

cd client && npm install && npm run dev           # app on :5173
```

For one process, run `npm run build` and open `:8000`; the server hosts the built client.

Without any settings you get guest play, with ratings against the computer kept in
`data/battleline.sqlite3`. For Google sign-in and rated games between people, fill in `.env` and
`client/.env.local` from the `.env.example` files, and run the SQL in `supabase/migrations/` on the
Supabase project.

## Put it online

`render.yaml` and the `Dockerfile` set it up on [Render](https://render.com): choose New, Blueprint, and
this repository. Things to know:

- **Plan.** General and the analysis need processor time, and a slower processor makes them slower, not
  worse. The free plan can't keep ratings and has a tenth of a processor.
- **One server only.** Games being played live in its memory, so a deploy or a restart ends them. Deploys
  are therefore started by hand, in Render's dashboard.
- **Ratings and records** against the computer are kept on the disk. Friends play as guests, and a guest
  is one browser. For sign-in, set `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `VITE_SUPABASE_URL` and
  `VITE_SUPABASE_ANON_KEY` in Render's dashboard and run `supabase/migrations/`.

On any other host: `docker build -t battleline . && docker run -p 10000:10000 battleline`. On an ARM
processor, add `--build-arg CPU_NAME=generic --build-arg CPU_FEATURES=` to the build.

## Layout

| Path | What it is |
| --- | --- |
| `battleline/engine.py`, `formations.py` | The rules. The only place they exist. |
| `battleline/game.py` | One game: checked moves, what each player may see, replayable records |
| `battleline/ai/` | Bots, the features they see, and the trained weights (`policy.npz`) |
| `server/` | Rooms, clocks, matches, sign-in, ratings (FastAPI and WebSockets) |
| `supabase/migrations/` | Tables and permissions for the Supabase project |
| `client/` | React app. Holds no rules: the server sends the list of legal actions |
| `training/` | Self-play training, head-to-head evaluation and the statistics page's numbers |

The engine is plain Python that [numba](https://numba.pydata.org) can compile. Training needs the
speed, and on the server it lets the strongest bot look further ahead. Everything still works
without it. After installing, compile once so that no player waits: `python -m battleline.ai.bot`.
The server doesn't need PyTorch.

## Tests

```sh
pip install -e ".[server,train,dev]"
pytest && ruff check . && (cd client && npx tsc --noEmit)
```

## Train the computer player

```sh
python -m training.train --minutes 45 --out runs/mine
python -m training.evaluate runs/mine/policy-00500.npz battleline/ai/policy.npz
cp runs/mine/policy-00500.npz battleline/ai/policy.npz    # use it in the game
```

[docs/AI.md](docs/AI.md) explains the method and how strong the result is.

New weights make a new bot, which has no rating yet. Measure it and commit `server/bot_ratings.json`:

```sh
python -m training.rate_bots
```

The Statistics page describes games between the bots, so gather those again too and commit
`client/src/statistics.json`:

```sh
caffeinate -i python -m training.gather_statistics
```

[docs/RATINGS.md](docs/RATINGS.md) explains the ratings, and how to export the games people played.
