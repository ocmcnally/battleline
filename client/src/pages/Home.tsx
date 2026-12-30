import { useEffect, useState } from "react";
import { CardFace } from "../game/cards";
import { describeClock } from "../game/terms";
import { useApi } from "../lib/api";
import { go } from "../lib/route";
import { useSession } from "../lib/session";
import { supabase } from "../lib/supabase";
import type { OpenTable } from "../protocol";

const BOTS = [
  { level: "recruit", name: "Recruit", text: "Plays by simple rules of thumb" },
  { level: "veteran", name: "Veteran", text: "Trained by self-play, but takes risks" },
  { level: "general", name: "General", text: "Always plays its best move" },
];
const MINUTES = [null, 3, 5, 10, 15];
const HERO = ["blue-8", "blue-9", "blue-10"];

export function Home() {
  const api = useApi();
  const session = useSession();
  const [tables, setTables] = useState<OpenTable[] | null>(null);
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
      <section className="masthead">
        <div className="hero-cards" aria-hidden="true">
          {HERO.map((card) => <span key={card} className="card"><CardFace card={card} /></span>)}
        </div>
        <div>
          <h1>Battle Line</h1>
          <p>Reiner Knizia's card game of nine Flags, for two.</p>
        </div>
        <nav>
          <a className="text-button" href="#/rules">Rules</a>
          {supabase && <a className="text-button" href="#/ranking">Ranking</a>}
          {session.signedIn && <a className="text-button" href="#/profile">{session.name}</a>}
          {supabase && !session.signedIn && (
            <button type="button" className="text-button" onClick={() => void session.signIn()}>
              Sign in with Google
            </button>
          )}
        </nav>
      </section>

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
          <h2>Play the computer</h2>
          <div className="choices">
            {BOTS.map((bot) => (
              <button
                key={bot.level}
                type="button"
                className="choice"
                disabled={busy}
                onClick={() => void enter("POST", "/api/bot-games", { level: bot.level, advanced })}
              >
                <strong>{bot.name}</strong>
                <span>{bot.text}</span>
              </button>
            ))}
          </div>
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
                    {t.rating && <> {t.rating.rating}{t.rating.provisional && "?"}</>}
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

      <label className="check advanced">
        <input type="checkbox" checked={advanced} onChange={(e) => setAdvanced(e.target.checked)} />
        <span>
          Use the Advanced Rule in games I start
          <small>Flags can only be claimed at the start of a turn, so there is time to answer with Tactics.</small>
        </span>
      </label>
    </main>
  );
}
