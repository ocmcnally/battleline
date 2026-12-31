import { useCallback, useEffect, useMemo, useState } from "react";
import { Card, sortHand } from "../game/cards";
import { ChanceChart } from "../game/ChanceChart";
import { GRADE_NAMES, GradeMark, isFlaw } from "../game/grades";
import { ReviewPanel, type Tab } from "../game/ReviewPanel";
import { describeTurn, marksOf, tacticIn, turnsOf } from "../game/story";
import { Table } from "../game/Table";
import { useReview } from "../game/useReview";
import { Dialog } from "../lib/Dialog";
import { useApi } from "../lib/api";
import { useMedia } from "../lib/useMedia";
import type { CardId, Draw, Replay, Verdict } from "../protocol";
import { Page } from "./Page";

/** A finished game, turn by turn, with an analysis of every move. */
export function ReplayPage({ roomId }: { roomId: string }) {
  const api = useApi();
  const [replay, setReplay] = useState<Replay | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [at, setAt] = useState(0); // how many turns have been played in the position on show
  const [revealed, setRevealed] = useState(true);
  const [explaining, setExplaining] = useState(false);
  const beside = useMedia("(min-width: 1100px)"); // otherwise the panel covers the table
  const [tab, setTab] = useState<Tab>("summary");
  const [open, setOpen] = useState(beside);
  const { review, failed } = useReview(roomId);

  useEffect(() => {
    api<Replay>("GET", `/api/rooms/${roomId}/replay`).then(setReplay, (e: Error) => setError(e.message));
  }, [api, roomId]);

  const last = replay ? replay.frames.length - 1 : 0;
  /** Going through the game brings up the move list. */
  const step = useCallback((by: number) => {
    setTab("moves");
    setAt((n) => Math.max(0, Math.min(last, n + by)));
  }, [last]);
  const jump = (turn: number) => {
    setTab("moves");
    setAt(turn);
  };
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
  const draws = useMemo(() => review?.draws.filter((d) => d.turn === at - 1) ?? [], [review, at]);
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
    <main className={`game replay ${open ? "with-panel" : ""}`}>
      <header className="player opp">
        <div className="who"><strong>{names.opp}</strong></div>
        <MiniHand cards={revealed ? (view.opp_cards ?? []) : []} />
        <nav>
          <button type="button" className="text-button" aria-pressed={revealed} onClick={() => setRevealed((r) => !r)}>
            {revealed ? "Hide their hand" : "Show their hand"}
          </button>
          {!open && (
            <button type="button" className="text-button" onClick={() => setOpen(true)}>Summary and moves</button>
          )}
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
          <Fortune draws={draws} />
        </div>
        <div className="scrubber">
          <button type="button" className="button quiet" onClick={() => step(-1)} disabled={at === 0}>Previous</button>
          <button type="button" className="button" onClick={() => step(1)} disabled={at === last}>Next</button>
          {nextFlaw !== undefined && (
            <button type="button" className="button quiet" onClick={() => jump(nextFlaw)}>Next weak move</button>
          )}
        </div>
        <ChanceChart review={review} names={{ me: "You", opp: names.opp }} at={at} last={last} onMove={jump} />
      </footer>
      {open && (
        <ReviewPanel
          tab={tab}
          onTab={setTab}
          turns={turns}
          review={review}
          failed={failed}
          names={{ me: "You", opp: names.opp }}
          at={at}
          onChoose={(n) => {
            jump(n);
            if (!beside) setOpen(false);
          }}
          onExplain={() => setExplaining(true)}
          onClose={() => setOpen(false)}
        />
      )}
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
  if (improvable.length === 0) return <p><GradeMark grade="best" /> <b>Best</b>: nothing stronger found.</p>;
  return improvable.map((v) => (
    <p key={v.event}>
      <GradeMark grade={v.grade} /> <b>{GRADE_NAMES[v.grade]}</b>, {points(v.loss)} given away.{" "}
      {v.better.length > 0 && <>Stronger: {describeTurn(v.better, true)}.</>}
    </p>
  ));
}

const NOTABLE = 0.05;

/** Draws that were clearly better or worse than the average card. */
function Fortune({ draws }: { draws: Draw[] }) {
  return draws.filter((d) => Math.abs(d.luck) >= NOTABLE).map((d) => (
    <p key={d.event}>
      <b>{d.luck > 0 ? "Lucky draw" : "Unlucky draw"}</b>: {points(Math.abs(d.luck))} {d.luck > 0 ? "better" : "worse"} than the average card.
    </p>
  ));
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
        <li><GradeMark grade="best" /> <b>Best</b>: gave away less than 2 points of winning chance</li>
        <li><GradeMark grade="fine" /> <b>Fine</b>: 2 points or more</li>
        <li><GradeMark grade="loose" /> <b>Loose</b>: 5 or more</li>
        <li><GradeMark grade="mistake" /> <b>Mistake</b>: 10 or more</li>
        <li><GradeMark grade="blunder" /> <b>Blunder</b>: 20 or more</li>
      </ul>
      <p>
        <b>Luck</b> compares each card drawn with the average of every card that could have come. It
        evens out over many games. Between equal players, 50 points decide a game.
      </p>
      <p>
        These are estimates. Grades allow for that: a move that seems to give away 6 points may still
        be called Fine if it could be under 5. The analysis can also miss a plan
        that General wouldn't think of. General looks a little better than it is, since the analysis
        thinks the same way.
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
