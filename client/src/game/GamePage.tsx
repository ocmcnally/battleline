import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { go } from "../lib/route";
import { playCardSound } from "../lib/sound";
import type { ActiveRoom, GameEvent, Side } from "../protocol";
import { Card, sortHand } from "./cards";
import { Clock } from "./Clock";
import { describeEvent, History } from "./History";
import { Table } from "./Table";
import { useRoom } from "./useRoom";
import { useTurn } from "./useTurn";
import { Waiting } from "./Waiting";

export function GamePage({ roomId }: { roomId: string }) {
  const { room, connected, gone, error, send } = useRoom(roomId);
  if (gone) {
    return (
      <main className="notice">
        <h1>This game has ended</h1>
        <p>{gone}</p>
        <a className="button" href="#/">Back to the start</a>
      </main>
    );
  }
  if (!room) return <main className="notice"><p>Setting the table…</p></main>;
  if (room.status === "waiting") return <Waiting room={room} />;
  return <Game key={room.room} room={room} connected={connected} error={error} send={send} />;
}

interface GameProps {
  room: ActiveRoom;
  connected: boolean;
  error: string | null;
  send: (message: object) => void;
}

function Game({ room, connected, error, send }: GameProps) {
  const { view, events, at } = room;
  const names = { me: room.names.me, opp: room.names.opp ?? "Opponent" };
  const [history, setHistory] = useState(false);
  const [sort, setSort] = useState<"color" | "value">("color");
  const [closed, setClosed] = useState(0); // game number whose result has been dismissed

  // `at` lives in a ref so that `act` stays stable and always refers to the table on screen.
  const seen = useRef(at);
  seen.current = at;
  const act = useCallback((id: number) => send({ type: "act", id, at: seen.current }), [send]);
  const turn = useTurn(view, act);

  const fresh = useMemo(() => freshCards(events), [events]);
  const hand = useMemo(() => sortHand(view.hand, sort), [view.hand, sort]);
  const latest = lastTurn(events);

  const count = useRef(events.length);
  useEffect(() => {
    const added = events.slice(count.current);
    count.current = events.length;
    if (added.some((e) => e.kind === "play" || e.kind === "place" || e.kind === "claim")) {
      playCardSound();
    }
  }, [events]);

  const { clear } = turn;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && clear();
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [clear]);

  const over = room.status === "over";
  const message = !connected ? "Reconnecting…" : (error ?? turn.prompt);

  return (
    <main className={`game ${view.turn === "me" ? "my-turn" : ""}`}>
      <header className="player opp">
        <Player side="opp" room={room} name={names.opp} />
        <span className="backs" aria-label={`${view.opp_hand.troops} Troops and ${view.opp_hand.tactics} Tactics in hand`}>
          {Array.from({ length: view.opp_hand.troops }, (_, i) => <i key={i} className="troops" />)}
          {Array.from({ length: view.opp_hand.tactics }, (_, i) => <i key={`t${i}`} className="tactics" />)}
        </span>
        <nav>
          <button type="button" className="text-button" onClick={() => setHistory((h) => !h)}>History</button>
          <a className="text-button" href="#/rules" target="_blank" rel="noreferrer">Rules</a>
          {over ? (
            <a className="text-button" href="#/">Leave</a>
          ) : (
            <button
              type="button"
              className="text-button"
              onClick={() => confirm("Resign this game?") && send({ type: "resign" })}
            >
              Resign
            </button>
          )}
        </nav>
      </header>

      <Table view={view} turn={turn} fresh={fresh} />

      <footer className="player me">
        <div className="status">
          <Player side="me" room={room} name={names.me} />
          <p className={`prompt ${error ? "error" : ""}`} role="status">
            {message || (view.turn === "opp" && !over
              ? (latest?.by === "me" ? `${names.opp} is thinking…` : describeOr(latest, names))
              : "")}
          </p>
          <div className="buttons">
            {turn.buttons.map((b) => (
              <button key={b.label} type="button" className={`button ${b.quiet ? "quiet" : ""}`} onClick={b.run}>
                {b.label}
              </button>
            ))}
            {over && closed === room.game_number && (
              <button type="button" className="button" onClick={() => setClosed(0)}>Result</button>
            )}
          </div>
        </div>
        <div className="hand" role="group" aria-label="Your hand">
          {hand.map((card) => (
            <Card
              key={card}
              card={card}
              selected={turn.selected === card}
              dim={view.turn === "me" && turn.canUse.size > 0 && !turn.canUse.has(card)}
              glow={view.phase === "scout_return"}
              onClick={
                view.phase === "play" || view.phase === "scout_return"
                  ? view.turn === "me" ? () => turn.pick(card) : undefined
                  : undefined
              }
              onDragStart={view.phase === "play" && turn.canUse.has(card) ? () => turn.lift(card) : undefined}
              onDragEnd={turn.clear}
            />
          ))}
          <button
            type="button"
            className="text-button sort"
            onClick={() => setSort(sort === "color" ? "value" : "color")}
          >
            Sort by {sort === "color" ? "value" : "color"}
          </button>
        </div>
      </footer>

      {history && <History events={events} names={names} view={view} onClose={() => setHistory(false)} />}
      {over && closed !== room.game_number && (
        <Result room={room} names={names} send={send} onClose={() => setClosed(room.game_number)} />
      )}
    </main>
  );
}

function describeOr(e: GameEvent | undefined, names: { me: string; opp: string }): string {
  return e ? describeEvent(e, names) : `${names.opp} plays first.`;
}

function Player({ side, room, name }: { side: Side; room: ActiveRoom; name: string }) {
  const { view, points, clock } = room;
  const flags = view.flags.filter((f) => f.claimed === side).length;
  const active = view.turn === side;
  return (
    <div className={`who ${active ? "active" : ""}`}>
      <strong>{name}</strong>
      <span className="score">
        {flags} {flags === 1 ? "Flag" : "Flags"}
        {room.game_number > 1 && <> · {points[side]} points</>}
      </span>
      {side === "opp" && !room.opp_present && <span className="away">Away</span>}
      {clock && <Clock ms={clock[side]} running={active} />}
    </div>
  );
}

function Result({
  room, names, send, onClose,
}: {
  room: ActiveRoom;
  names: { me: string; opp: string };
  send: (message: object) => void;
  onClose: () => void;
}) {
  const { view, points, rematch, ratings } = room;
  const last = room.events.at(-1);
  const title = view.drawn_game ? "Stalemate" : view.winner === "me" ? "You won" : `${names.opp} won`;
  const flags = (side: Side) => view.flags.filter((f) => f.claimed === side).length;
  const how =
    last?.kind === "resign" || last?.kind === "timeout"
      ? `${describeEvent(last, names)}.`
      : view.drawn_game
        ? "Neither side could move, and no Flag could be claimed."
        : flags(view.winner!) >= 5
          ? "An Envelopment: five Flags."
          : "A Breakthrough: three Flags in a row.";
  const change = ratings && ratings.me.after.rating - ratings.me.before.rating;
  return (
    <div className="veil" onClick={onClose}>
      <section className="result" role="dialog" aria-label={title} onClick={(e) => e.stopPropagation()}>
        <h1>{title}</h1>
        <p>{how}</p>
        <table>
          <thead><tr><th /><th>Flags</th><th>Match points</th></tr></thead>
          <tbody>
            <tr><td>{names.me}</td><td>{flags("me")}</td><td>{points.me}</td></tr>
            <tr><td>{names.opp}</td><td>{flags("opp")}</td><td>{points.opp}</td></tr>
          </tbody>
        </table>
        {ratings && (
          <p>
            Your {room.terms.category} rating is now <b>{ratings.me.after.rating}</b> (
            {change! >= 0 ? "+" : "−"}{Math.abs(change!)}).
          </p>
        )}
        <div className="buttons">
          <button type="button" className="button" disabled={rematch.me} onClick={() => send({ type: "rematch" })}>
            {rematch.me ? `Waiting for ${names.opp}…` : rematch.opp ? "Accept rematch" : "Play again"}
          </button>
          <button type="button" className="button quiet" onClick={() => go(`/replay/${room.room}`)}>Replay</button>
          <button type="button" className="button quiet" onClick={onClose}>Look at the table</button>
        </div>
      </section>
    </div>
  );
}

function lastTurn(events: GameEvent[]): GameEvent | undefined {
  return events.filter((e) => e.kind !== "draw" && e.kind !== "end" && e.kind !== "return").at(-1);
}

/** What the opponent put down since your own last action. */
function freshCards(events: GameEvent[]): Set<string> {
  const out = new Set<string>();
  for (let i = events.length - 1; i >= 0 && events[i].by === "opp"; i--) {
    const e = events[i];
    if ((e.kind === "play" || e.kind === "place") && e.card) out.add(`${e.flag}:${e.card}`);
  }
  return out;
}
