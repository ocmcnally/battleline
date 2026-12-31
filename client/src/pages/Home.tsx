import { useEffect, useState } from "react";
import { CardFace } from "../game/cards";
import { FIGURES } from "../game/figures";
import { Pennant } from "../game/Table";
import { describeClock } from "../game/terms";
import { useApi } from "../lib/api";
import { showRating } from "../lib/rating";
import { go } from "../lib/route";
import { useSession } from "../lib/session";
import { supabase } from "../lib/supabase";
import type { ComputerRatings, OpenTable } from "../protocol";

const BOTS = [
  { level: "recruit", figure: 1, color: "green", name: "Recruit", text: "Plays by simple rules of thumb" },
  { level: "veteran", figure: 5, color: "blue", name: "Veteran", text: "Trained by self-play, but takes risks" },
  { level: "general", figure: 10, color: "red", name: "General", text: "Always plays its best move" },
];
const MINUTES = [null, 3, 5, 10, 15];
/** Cards standing at the last five Flags of the picture, rear card first. */
const HERO = [
  ["purple-6"],
  ["yellow-8", "orange-8"],
  ["red-10", "red-9", "red-8"],
  [],
  ["blue-3", "green-4"],
];

export function Home() {
  const api = useApi();
  const session = useSession();
  const [tables, setTables] = useState<OpenTable[] | null>(null);
  const [ratings, setRatings] = useState<ComputerRatings | null>(null);
  const [current, setCurrent] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [minutes, setMinutes] = useState<number | null>(null);
  const [increment, setIncrement] = useState(0);
  const [rated, setRated] = useState(false);

  useEffect(() => {
    const load = () =>
      Promise.all([
        api<OpenTable[]>("GET", "/api/tables").then(setTables),
        api<{ room: { id: string } | null }>("GET", "/api/me").then((me) => setCurrent(me.room?.id ?? null)),
      ]).then(() => setError(null), (e: Error) => setError(e.message));
    void load();
    const timer = setInterval(load, 4000);
    return () => clearInterval(timer);
  }, [api]);

  useEffect(() => {
    api<ComputerRatings>("GET", "/api/ratings").then(setRatings, () => setRatings(null));
  }, [api]);

  async function enter(method: string, path: string, body?: object) {
    setBusy(true);
    try {
      go(`/game/${(await api<{ room: string }>(method, path, body)).room}`);
    } catch (e) {
      setError((e as Error).message);
      setBusy(false);
    }
  }

  return (
    <main className="home">
      <header className="masthead">
        <div className="wide top">
          <nav>
            <a className="text-button" href="#/rules">Rules</a>
            <a className="text-button" href="#/ranking">Ranking</a>
            <a className="text-button" href="#/statistics">Statistics</a>
            <a className="text-button" href="#/profile">{session.signedIn ? session.name : "Profile"}</a>
            {supabase && !session.signedIn && (
              <button type="button" className="text-button" onClick={() => void session.signIn()}>
                Sign in with Google
              </button>
            )}
          </nav>
        </div>
        <div className="wide field-of-nine">
          <h1>Battle Line</h1>
          {HERO.map((cards, i) => (
            <div key={i} className="stack" style={{ gridColumn: i + 5 }} aria-hidden="true">
              {cards.map((card) => <span key={card} className="card"><CardFace card={card} /></span>)}
            </div>
          ))}
        </div>
        <div className="band">
          <div className="wide field-of-nine" aria-hidden="true">
            {Array.from({ length: 9 }, (_, i) => <Pennant key={i} number={i + 1} />)}
          </div>
        </div>
      </header>

      <div className="wide">
      {error && <p className="banner error" role="alert">{error}</p>}
      {session.profile && !session.profile.nameChosen && (
        <p className="banner">
          Other players see you as {session.profile.name}. <a className="button" href="#/profile">Choose a name</a>
        </p>
      )}
      {current && (
        <p className="banner">
          You have a game in progress. <a className="button" href={`#/game/${current}`}>Return to it</a>
        </p>
      )}

      <div className="columns">
        <section>
          <div className="heading">
            <h2>Play the computer</h2>
            {ratings?.me && <p>Your rating: <b>{showRating(ratings.me)}</b></p>}
          </div>
          <div className="choices">
            {BOTS.map((bot) => (
              <button
                key={bot.level}
                type="button"
                className={`choice ${bot.color}`}
                disabled={busy}
                onClick={() => void enter("POST", "/api/bot-games", { level: bot.level, advanced })}
              >
                <strong>{bot.name}</strong>
                {ratings && bot.level in ratings.bots && (
                  <b className="rating">{showRating(ratings.bots[bot.level])}</b>
                )}
                <span>{bot.text}</span>
                <svg viewBox="0 0 48 48" fill="currentColor" aria-hidden="true">{FIGURES[bot.figure]}</svg>
              </button>
            ))}
          </div>
          <label className="check advanced">
            <input type="checkbox" checked={advanced} onChange={(e) => setAdvanced(e.target.checked)} />
            <span>
              Use the Advanced Rule in games I start
              <small>Flags can only be claimed at the start of a turn, so there is time to answer with Tactics.</small>
            </span>
          </label>
        </section>

        <section>
          <h2>Play a person</h2>
          {!session.signedIn && (
            <label className="field">
              Your name
              <input
                value={session.name}
                maxLength={20}
                onChange={(e) => session.setGuestName(e.target.value)}
              />
            </label>
          )}
          <fieldset>
            <legend>Minutes each</legend>
            <div className="segments">
              {MINUTES.map((m) => (
                <button key={String(m)} type="button" aria-pressed={minutes === m} onClick={() => setMinutes(m)}>
                  {m ?? "No clock"}
                </button>
              ))}
            </div>
          </fieldset>
          {minutes && (
            <fieldset>
              <legend>Seconds added per turn</legend>
              <div className="segments">
                {[0, 5, 10, 20].map((s) => (
                  <button key={s} type="button" aria-pressed={increment === s} onClick={() => setIncrement(s)}>{s}</button>
                ))}
              </div>
            </fieldset>
          )}
          {session.signedIn && minutes && (
            <label className="check">
              <input type="checkbox" checked={rated} onChange={(e) => setRated(e.target.checked)} />
              Rated
            </label>
          )}
          <button
            type="button"
            className="button"
            disabled={busy}
            onClick={() =>
              void enter("POST", "/api/tables", {
                time_ms: minutes && minutes * 60_000,
                increment_ms: minutes ? increment * 1000 : 0,
                rated: Boolean(rated && minutes && session.signedIn),
                advanced,
              })
            }
          >
            Open a game
          </button>

          <h3>Open games</h3>
          {tables?.length ? (
            <ul className="tables">
              {tables.map((t) => (
                <li key={t.room}>
                  <span>
                    <strong>{t.creator}</strong>
                    {t.rating && <> {showRating(t.rating)}</>}
                    <small>
                      {describeClock(t)}{t.rated && ", rated"}{t.advanced && ", Advanced Rule"}
                    </small>
                  </span>
                  <button
                    type="button"
                    className="button quiet"
                    disabled={busy}
                    onClick={() => void enter("POST", `/api/tables/${t.room}/join`)}
                  >
                    Join
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted">{tables ? "Nobody is waiting right now." : "Looking…"}</p>
          )}
        </section>
      </div>

      <footer className="credit">Game design by Reiner Knizia</footer>
      </div>
    </main>
  );
}
