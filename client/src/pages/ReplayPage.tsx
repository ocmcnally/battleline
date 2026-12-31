import { useCallback, useEffect, useState } from "react";
import { Card, sortHand } from "../game/cards";
import { describeTurn, marksOf } from "../game/story";
import { Table } from "../game/Table";
import { useApi } from "../lib/api";
import type { CardId, Replay } from "../protocol";
import { Page } from "./Page";

export function ReplayPage({ roomId }: { roomId: string }) {
  const api = useApi();
  const [replay, setReplay] = useState<Replay | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [at, setAt] = useState(0);
  const [revealed, setRevealed] = useState(true);

  useEffect(() => {
    api<Replay>("GET", `/api/rooms/${roomId}/replay`).then(setReplay, (e: Error) => setError(e.message));
  }, [api, roomId]);

  const last = replay ? replay.frames.length - 1 : 0;
  const step = useCallback((by: number) => setAt((n) => Math.max(0, Math.min(last, n + by))), [last]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return;
      if (e.key === "ArrowRight") step(1);
      if (e.key === "ArrowLeft") step(-1);
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [step]);

  if (error) return <Page title="Replay"><p className="error">{error}</p></Page>;
  if (!replay) return <main className="notice"><p>Loading the replay…</p></main>;
  const view = replay.frames[at];
  const event = at > 0 ? replay.events[at - 1] : null;
  const marks = marksOf(event ? [event] : []);
  return (
    <main className="game replay">
      <header className="player opp">
        <div className="who"><strong>{replay.names.opp}</strong></div>
        <MiniHand cards={revealed ? (view.opp_cards ?? []) : []} />
        <nav>
          <button type="button" className="text-button" aria-pressed={revealed} onClick={() => setRevealed((r) => !r)}>
            {revealed ? "Hide their hand" : "Show their hand"}
          </button>
          <a className="text-button" href={`#/game/${roomId}`}>Back to the game</a></nav>
      </header>
      <Table view={view} marks={marks} />
      <footer className="player me">
        <div className="who"><strong>{replay.names.me}</strong></div>
        <p className="prompt" role="status">
          {event ? <>{replay.names[event.by]} {describeTurn([event])}.</> : "The deal."}
        </p>
        <MiniHand cards={view.hand} />
        <div className="scrubber">
          <button type="button" className="button quiet" onClick={() => step(-1)} disabled={at === 0}>Back</button>
          <input
            type="range"
            min={0}
            max={last}
            value={at}
            aria-label="Position in the game"
            onChange={(e) => setAt(Number(e.target.value))}
          />
          <button type="button" className="button" onClick={() => step(1)} disabled={at === last}>Next</button>
        </div>
      </footer>
    </main>
  );
}

function MiniHand({ cards }: { cards: CardId[] }) {
  return (
    <div className="mini-hand">
      {sortHand(cards, "color").map((card) => <Card key={card} card={card} />)}
    </div>
  );
}
