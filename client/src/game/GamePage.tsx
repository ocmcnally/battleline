import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Dialog } from "../lib/Dialog";
import { go } from "../lib/route";
import { playCardSound } from "../lib/sound";
import { PHONE, useMedia } from "../lib/useMedia";
import type { ActiveRoom, Side } from "../protocol";
import { Card, cardName, parseTroop, sortHand } from "./cards";
import { Clock } from "./Clock";
import { History } from "./History";
import { describeTurn, latestTurn, marksOf } from "./story";
import { Decks, Table } from "./Table";
import { useKeys } from "./useKeys";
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
  const [resigning, setResigning] = useState(false);
  const [sort, setSort] = useState<"color" | "value">("color");
  const [closed, setClosed] = useState(0); // game number whose result has been dismissed
  const phone = useMedia(PHONE);
  const root = useRef<HTMLElement>(null);

  // `at` lives in a ref so that `act` stays stable and always refers to the table on screen.
  const seen = useRef(at);
  seen.current = at;
  const act = useCallback((id: number) => send({ type: "act", id, at: seen.current }), [send]);
  const turn = useTurn(view, act);

  const theirs = useMemo(() => latestTurn(events, "opp"), [events]);
  const mine = useMemo(() => latestTurn(events, "me"), [events]);
  const marks = useMemo(() => marksOf(theirs), [theirs]);
  const drawn = useMemo(() => new Set(mine.filter((e) => e.kind === "draw").map((e) => e.card)), [mine]);
  const hand = useMemo(() => sortHand(view.hand, sort), [view.hand, sort]);

  const count = useRef(events.length);
  useEffect(() => {
    const added = events.slice(count.current);
    count.current = events.length;
    if (added.some((e) => e.kind === "play" || e.kind === "place" || e.kind === "claim")) {
      playCardSound();
    }
  }, [events]);

  const over = room.status === "over";
  const myTurn = view.turn === "me";
  useEffect(() => {
    document.title = over ? "Game over – Battle Line" : myTurn ? "Your turn – Battle Line" : "Battle Line";
    return () => {
      document.title = "Battle Line";
    };
  }, [myTurn, over]);

  const next =
    view.phase === "draw" || view.phase === "scout_draw"
      ? ".deck:not(:disabled), .order .button"
      : view.phase === "redeploy_to" || view.phase === "traitor_to"
        ? ".pennant:not(:disabled)"
        : ".hand button.card, .order .button";
  useKeys(root, `${at}:${view.turn}`, next, turn.clear);

  const showResult = over && closed !== room.game_number;
  const nav = (
    <>
      <button type="button" className="text-button" aria-expanded={history} onClick={() => setHistory((h) => !h)}>
        History
      </button>
      <a className="text-button" href="#/rules" target="_blank" rel="noreferrer">Rules</a>
      {over ? (
        <a className="text-button" href="#/">Leave</a>
      ) : (
        <button type="button" className="text-button" onClick={() => setResigning(true)}>Resign</button>
      )}
    </>
  );

  return (
    <main ref={root} className={`game ${history ? "with-history" : ""}`}>
      <header className="player opp">
        <Player side="opp" room={room} name={names.opp} />
        <span
          className="backs"
          role="img"
          aria-label={`${names.opp} holds ${view.opp_hand.troops} Troop and ${view.opp_hand.tactics} Tactics cards`}
        >
          {Array.from({ length: view.opp_hand.troops }, (_, i) => <i key={i} className="troops" />)}
          {Array.from({ length: view.opp_hand.tactics }, (_, i) => <i key={`t${i}`} className="tactics" />)}
        </span>
        <p className="report" role="status"><Report room={room} theirs={theirs} name={names.opp} /></p>
        {phone ? (
          <details className="menu" onClick={(e) => (e.target as Element).closest("button, a") && (e.currentTarget.open = false)}>
            <summary>Menu</summary>
            <nav>{nav}</nav>
          </details>
        ) : (
          <nav>{nav}</nav>
        )}
      </header>

      <Table view={view} turn={turn} marks={marks} />

      <footer className="player me">
        <Player side="me" room={room} name={names.me} />
        <div className="order">
          <p className={myTurn ? "prompt" : "prompt idle"} role="status">
            {!connected ? (
              "Reconnecting…"
            ) : error ? (
              <span className="error">{error}</span>
            ) : turn.prompt ? (
              turn.prompt
            ) : over ? (
              outcome(room, names.opp)
            ) : mine.length > 0 && !myTurn ? (
              <>You {describeTurn(mine)}.</>
            ) : null}
          </p>
          {turn.buttons.map((b) => (
            <button key={b.label} type="button" className={`button ${b.quiet ? "quiet" : ""}`} onClick={b.run}>
              {b.label}
            </button>
          ))}
          {over && !showResult && (
            <button type="button" className="button" onClick={() => setClosed(0)}>Result</button>
          )}
        </div>
        <div
          className="hand"
          role="group"
          aria-label="Your hand"
          style={{ "--n": Math.max(7, hand.length + (view.held && myTurn ? 1 : 0)) } as React.CSSProperties}
        >
          {view.held && myTurn && (
            <span className="held">
              <Card card={view.held} selected />
              <span className="sr-only">{cardName(view.held)} is waiting for a Flag</span>
            </span>
          )}
          {hand.map((card) => {
            const choosing = myTurn && (view.phase === "play" || view.phase === "scout_return");
            const reading = !myTurn && !over && !parseTroop(card);
            return (
              <Card
                key={card}
                card={card}
                selected={turn.selected === card}
                dim={myTurn && turn.canUse.size > 0 && !turn.canUse.has(card)}
                drawn={drawn.has(card)}
                onClick={choosing || reading ? () => turn.pick(card) : undefined}
                onDragStart={view.phase === "play" && turn.canUse.has(card) ? () => turn.lift(card) : undefined}
                onDragEnd={turn.clear}
              />
            );
          })}
        </div>
        <button type="button" className="text-button sort" onClick={() => setSort(sort === "color" ? "value" : "color")}>
          Sort by {sort === "color" ? "value" : "color"}
        </button>
        {phone && <Decks view={view} turn={turn} />}
      </footer>

      {history && <History events={events} names={names} view={view} onClose={() => setHistory(false)} />}
      {resigning && !over && (
        <Dialog title="Resign this game?" onClose={() => setResigning(false)}>
          <p>{names.opp} wins if you do.</p>
          <div className="buttons">
            <button type="button" className="button" onClick={() => send({ type: "resign" })}>Resign</button>
            <button type="button" className="button quiet" onClick={() => setResigning(false)}>Keep playing</button>
          </div>
        </Dialog>
      )}
      {showResult && <Result room={room} names={names} send={send} onClose={() => setClosed(room.game_number)} />}
    </main>
  );
}

/** What the opponent is doing, or did on their latest turn. */
function Report({ room, theirs, name }: { room: ActiveRoom; theirs: ActiveRoom["events"]; name: string }) {
  const { view, events } = room;
  const acting = events.at(-1)?.by === "opp";
  if (view.turn === "opp" && !acting) {
    if (!room.opp_present) return <>{name} is away.</>;
    return events.length ? <>Thinking…</> : <>{name} plays first.</>;
  }
  if (theirs.length === 0) return view.turn === "me" ? <>You play first.</> : null;
  return (
    <>
      <span className="sr-only">{name}</span>{" "}
      <span className="lead-verb">{describeTurn(theirs)}{view.turn === "opp" ? "…" : "."}</span>
    </>
  );
}

function Player({ side, room, name }: { side: Side; room: ActiveRoom; name: string }) {
  const { view, points, clock } = room;
  const flags = view.flags.filter((f) => f.claimed === side).length;
  const active = view.turn === side;
  return (
    <div className={`who ${active ? "active" : ""}`}>
      <strong title={name}>{name}</strong>
      <span className="score">
        {flags} {flags === 1 ? "Flag" : "Flags"}
        {room.game_number > 1 && <>, {points[side]} points</>}
      </span>
      {side === "opp" && !room.opp_present && <span className="away">Away</span>}
      {clock && <Clock ms={clock[side]} running={active} />}
    </div>
  );
}

const flagsOf = (room: ActiveRoom, side: Side) => room.view.flags.filter((f) => f.claimed === side).length;

function outcome(room: ActiveRoom, opponent: string): string {
  if (room.view.drawn_game) return "Stalemate.";
  return room.view.winner === "me" ? "You won." : `${opponent} won.`;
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
  const how =
    last?.kind === "resign" || last?.kind === "timeout"
      ? <>{last.by === "me" ? "You" : names.opp} {describeTurn([last])}.</>
      : view.drawn_game
        ? "Neither side could move, and no Flag could be claimed."
        : flagsOf(room, view.winner!) >= 5
          ? "An Envelopment: five Flags."
          : "A Breakthrough: three Flags in a row.";
  const change = ratings && ratings.me.after.rating - ratings.me.before.rating;
  return (
    <Dialog title={outcome(room, names.opp).slice(0, -1)} onClose={onClose}>
      <p>{how}</p>
      <ol className="final-line" aria-label="Who holds each Flag">
        {view.flags.map((f, i) => (
          <li key={i} className={f.claimed ?? "none"}>
            <span className="sr-only">
              {f.claimed === "me" ? names.me : f.claimed === "opp" ? names.opp : "Nobody"}
            </span>
          </li>
        ))}
      </ol>
      <table>
        <thead><tr><td /><th scope="col">Flags</th><th scope="col">Match points</th></tr></thead>
        <tbody>
          <tr><th scope="row">{names.opp}</th><td>{flagsOf(room, "opp")}</td><td>{points.opp}</td></tr>
          <tr><th scope="row">{names.me}</th><td>{flagsOf(room, "me")}</td><td>{points.me}</td></tr>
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
    </Dialog>
  );
}
