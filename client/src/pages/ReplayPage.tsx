import { useCallback, useEffect, useMemo, useState } from "react";
import { Card, sortHand } from "../game/cards";
import { ChanceChart, FlawMark, FLAWS, isFlaw } from "../game/ChanceChart";
import { describeTurn, marksOf, tacticIn, turnsOf } from "../game/story";
import { Table } from "../game/Table";
import { useReview } from "../game/useReview";
import { Dialog } from "../lib/Dialog";
import { useApi } from "../lib/api";
import type { CardId, Replay, Review, Side, Verdict } from "../protocol";
import { Page } from "./Page";

/** A finished game, turn by turn, with an analysis of every move. */
export function ReplayPage({ roomId }: { roomId: string }) {
  const api = useApi();
  const [replay, setReplay] = useState<Replay | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [at, setAt] = useState(0); // how many turns have been played in the position on show
  const [revealed, setRevealed] = useState(true);
  const [explaining, setExplaining] = useState(false);
  const { review, failed } = useReview(roomId);

  useEffect(() => {
    api<Replay>("GET", `/api/rooms/${roomId}/replay`).then(setReplay, (e: Error) => setError(e.message));
  }, [api, roomId]);

  const last = replay ? replay.frames.length - 1 : 0;
  const step = useCallback((by: number) => setAt((n) => Math.max(0, Math.min(last, n + by))), [last]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === "ArrowRight") step(1);
      if (e.key === "ArrowLeft") step(-1);
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [step]);

  const turns = useMemo(() => turnsOf(replay?.events ?? []), [replay]);
  const turn = at > 0 ? turns[at - 1] : undefined;
  const marks = useMemo(() => marksOf(turn ?? []), [turn]);
  const verdicts = useMemo(() => review?.moves.filter((m) => m.turn === at - 1) ?? [], [review, at]);
  const advised = useMemo(
    () => new Set(verdicts.filter((v) => isFlaw(v.grade)).flatMap((v) => v.better.map((s) => `${v.by}:${s.flag}`))),
    [verdicts],
  );

  if (error) return <Page title="Review"><p className="error">{error}</p></Page>;
  if (!replay) return <main className="notice"><p>Loading the game…</p></main>;
  const { names } = replay;
  const view = replay.frames[at];
  const mine = [...new Set(review?.moves.filter((m) => m.by === "me" && isFlaw(m.grade)).map((m) => m.turn + 1))];
  const nextFlaw = mine.find((n) => n > at) ?? mine[0];
  return (
    <main className="game replay">
      <header className="player opp">
        <div className="who"><strong>{names.opp}</strong></div>
        <MiniHand cards={revealed ? (view.opp_cards ?? []) : []} />
        <nav>
          <button type="button" className="text-button" aria-pressed={revealed} onClick={() => setRevealed((r) => !r)}>
            {revealed ? "Hide their hand" : "Show their hand"}
          </button>
          <button type="button" className="text-button" onClick={() => setExplaining(true)}>How this works</button>
          <a className="text-button" href={`#/game/${roomId}`}>Back to game</a>
        </nav>
      </header>
      <Table view={view} marks={marks} tactic={tacticIn(turn ?? [])} advised={advised} />
      <footer className="player me">
        <div className="who"><strong>{names.me}</strong></div>
        <MiniHand cards={view.hand} />
        <div className="account" role="status">
          <p>
            {turn ? <><b>{at}.</b> {turn[0].by === "me" ? "You" : names.opp} {describeTurn(turn)}.</> : "The deal."}
          </p>
          <Verdicts verdicts={verdicts} />
        </div>
        <Summary review={review} failed={failed} names={names} />
        <div className="scrubber">
          <button type="button" className="button quiet" onClick={() => step(-1)} disabled={at === 0}>Previous</button>
          <button type="button" className="button" onClick={() => step(1)} disabled={at === last}>Next</button>
          {nextFlaw !== undefined && (
            <button type="button" className="button quiet" onClick={() => setAt(nextFlaw)}>Next weak move</button>
          )}
        </div>
        <ChanceChart review={review} names={{ me: "You", opp: names.opp }} at={at} last={last} onMove={setAt} />
      </footer>
      {explaining && <Explanation onClose={() => setExplaining(false)} />}
    </main>
  );
}

const points = (loss: number) => {
  const n = Math.max(1, Math.round(loss * 100));
  return `${n} ${n === 1 ? "point" : "points"}`;
};

/** What the analysis says about each decision in a turn, or that there was nothing to improve. */
function Verdicts({ verdicts }: { verdicts: Verdict[] }) {
  if (verdicts.length === 0) return null;
  const improvable = verdicts.filter((v) => v.grade !== "best");
  if (improvable.length === 0) return <p>Best: nothing stronger found.</p>;
  return improvable.map((v) => (
    <p key={v.event}>
      {isFlaw(v.grade) && <FlawMark grade={v.grade} />}
      <b>{v.grade[0].toUpperCase() + v.grade.slice(1)}</b>, {points(v.loss)} given away.{" "}
      {v.better.length > 0 && <>Stronger: {describeTurn(v.better, true)}.</>}
    </p>
  ));
}

const PLURAL = { loose: "loose", mistake: "mistakes", blunder: "blunders" };

/** How many weak moves each player made. Also the key to the marks on the chart. */
function Summary({ review, failed, names }: { review: Review | null; failed: boolean; names: Record<Side, string> }) {
  if (failed) return <p className="summary error">The analysis isn't available.</p>;
  if (!review || review.progress < 1) {
    return <p className="summary">Analysing… {Math.round((review?.progress ?? 0) * 100)}%</p>;
  }
  return (
    <table className="summary">
      <tbody>
        {(["opp", "me"] as const).map((side) => (
          <tr key={side}>
            <th scope="row">{side === "me" ? "You" : names.opp}</th>
            {FLAWS.map((grade) => {
              const n = review.moves.filter((m) => m.by === side && m.grade === grade).length;
              return (
                <td key={grade}>
                  <FlawMark grade={grade} /> {n} {n === 1 ? grade : PLURAL[grade]}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Explanation({ onClose }: { onClose: () => void }) {
  return (
    <Dialog title="How the analysis works" onClose={onClose}>
      <p>
        The computer plays each position forward many times with General's own network.
      </p>
      <p>
        <b>The chart</b> shows who was winning with both hands known, if two equal players carried on
        from there. It moves with luck as well as with good and bad play.
      </p>
      <p>
        <b>Moves</b> are judged only by what their player could see, so nobody is blamed for a card
        they couldn't know about. Each move is compared with the strongest one found:
      </p>
      <ul className="grades">
        <li><b>Best</b>: gave away less than 2 points of winning chance</li>
        <li><b>Fine</b>: 2 to 5 points</li>
        <li><FlawMark grade="loose" /> <b>Loose</b>: 5 to 10</li>
        <li><FlawMark grade="mistake" /> <b>Mistake</b>: 10 to 20</li>
        <li><FlawMark grade="blunder" /> <b>Blunder</b>: 20 or more</li>
      </ul>
      <p>
        These are estimates. When it isn't sure, a move gets the kinder grade, and it can miss a plan
        that General wouldn't think of.
      </p>
      <div className="buttons">
        <button type="button" className="button" onClick={onClose}>Close</button>
      </div>
    </Dialog>
  );
}

function MiniHand({ cards }: { cards: CardId[] }) {
  return (
    <div className="mini-hand">
      {sortHand(cards, "color").map((card) => <Card key={card} card={card} />)}
    </div>
  );
}
