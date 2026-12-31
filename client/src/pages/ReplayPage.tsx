import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { Card, sortHand } from "../game/cards";
import { ChanceChart } from "../game/ChanceChart";
import { GRADE_NAMES, GradeMark, gradeOf, GRADES, isFlaw, LIMITS, percent, WINNING } from "../game/grades";
import { byTurn, ReviewPanel, type Tab } from "../game/ReviewPanel";
import { describeTurn, marksOf, tacticIn, turnsOf } from "../game/story";
import { Score } from "../game/Score";
import { Table } from "../game/Table";
import { Why } from "../game/Why";
import { useReview } from "../game/useReview";
import { Dialog } from "../lib/Dialog";
import { useApi } from "../lib/api";
import { useMedia } from "../lib/useMedia";
import type { CardId, Draw, GameEvent, Replay, Verdict } from "../protocol";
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
  const drawn = useMemo(() => new Set((turn ?? []).filter((e) => e.kind === "draw").map((e) => e.card)), [turn]);
  const advised = useMemo(
    () => new Set(verdicts.filter((v) => isFlaw(v.loss)).flatMap((v) => v.better.map((s) => `${v.by}:${s.flag}`))),
    [verdicts],
  );

  if (error) return <Page title="Review"><p className="error">{error}</p></Page>;
  if (!replay) return <main className="notice"><p>Loading the game…</p></main>;
  const { names } = replay;
  const view = replay.frames[at];
  const mine = [...byTurn(review?.moves ?? []).values()].filter((t) => t.by === "me" && isFlaw(t.loss)).map((t) => t.turn + 1);
  const nextFlaw = mine.find((n) => n > at) ?? mine[0];
  return (
    <main className={`game replay ${open ? "with-panel" : ""}`}>
      <header className="player opp">
        <div className="who"><strong>{names.opp}</strong> <span className="score"><Score view={view} side="opp" /></span></div>
        <MiniHand cards={revealed ? (view.opp_cards ?? []) : []} drawn={drawn} />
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
        <div className="mine">
          <MiniHand cards={view.hand} drawn={drawn} />
          <span className="score"><Score view={view} side="me" /></span>
        </div>
        <div className="account" role="status">
          <p>
            {turn ? <><b>{at}.</b> {turn[0].by === "me" ? "You" : names.opp} {describeTurn(turn)}.</> : "The deal."}
          </p>
          <Verdicts verdicts={verdicts} draws={draws} events={replay.events} names={names} />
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

/** A turn's decisions fall into these, whatever their number: Scout alone takes six. */
const PARTS = ["Play", "Draw", "Put back"] as const;
const partOf = (e: GameEvent) => (e.kind === "draw" || e.kind === "end" ? "Draw" : e.kind === "return" ? "Put back" : "Play");

/** How good each part of a turn was, and how lucky the cards it drew. */
function Verdicts({
  verdicts, draws, events, names,
}: { verdicts: Verdict[]; draws: Draw[]; events: GameEvent[]; names: Replay["names"] }) {
  return PARTS.map((part) => {
    const judged = verdicts.filter((v) => partOf(events[v.event]) === part);
    const drawn = part === "Draw" ? draws : [];
    if (judged.length + drawn.length === 0) return null;
    return (
      <p key={part}>
        <b>{part}:</b> {judged.length > 0 && <Judgement verdicts={judged} names={names} />} {drawn.length > 0 && <Fortune draws={drawn} />}
      </p>
    );
  });
}

function Judgement({ verdicts, names }: { verdicts: Verdict[]; names: Replay["names"] }): ReactNode {
  const worst = verdicts.reduce((a, b) => (b.loss > a.loss ? b : a));
  const loss = verdicts.reduce((sum, v) => sum + v.loss, 0);
  const grade = gradeOf(verdicts);
  // Why the stronger move is stronger, or why there was no other.
  const why = isFlaw(loss) || grade === "only" ? (worst.options[0]?.why ?? []) : [];
  return (
    <>
      <GradeMark grade={grade} /> {GRADE_NAMES[grade]}
      {loss > 0 && <>, {percent(loss)} given away</>}.
      {worst.better.length > 0 && <> Stronger: {describeTurn(worst.better, true)}.</>}
      {why.length > 0 && <> <Why facts={why} by={worst.by} names={names} /></>}
    </>
  );
}

function Fortune({ draws }: { draws: Draw[] }) {
  const luck = draws.reduce((sum, d) => sum + d.luck, 0);
  const cards = draws.length > 1 ? "Cards" : "Card";
  if (Math.abs(luck) < 0.0005) return <>{cards} no better or worse than average.</>;
  return <>{cards} {percent(luck)} {luck > 0 ? "better" : "worse"} than average.</>;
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
        they couldn't know about. Each
        play and each choice of deck is compared with the strongest one found:
      </p>
      <ul className="grades">
        {GRADES.map((grade) => (
          <li key={grade}>
            <GradeMark grade={grade} /> <b>{GRADE_NAMES[grade]}</b>:{" "}
            {grade === "missed"
              ? `gave away ${LIMITS.mistake * 100}% or more, and with it a chance of winning of at least ${WINNING * 100}%`
              : grade === "only"
              ? `the best, when all others tried gave away ${LIMITS.mistake * 100}% or more`
              : grade === "best"
                ? `gave away less than ${LIMITS.good * 100}% of the chance of winning`
                : `${Math.round(LIMITS[grade] * 1000) / 10}% or more`}
          </li>
        ))}
      </ul>
      <p>The summary adds these up over the game, so a total can pass 100%.</p>
      <p>
        <b>Luck</b> compares each card drawn with the average of every card that could have come. It
        evens out over many games. The luck in a game adds up: 10% in your favor turns an even
        game into one you win 60% of the time.
      </p>
      <p>
        <b>The reasons</b> given for a move are what sets it apart from the one played, or from the
        strongest. What can be claimed or beaten is worked out from the rules and the cards its player
        could see. How often a Flag is won is counted over games the computer played on from there.
      </p>
      <p>
        <b>Possible hands</b> are counted exactly, close to the end. Every hand the opponent could have
        had is tried with every reply. The move wins next turn against the hands counted; against the
        others, the opponent has a reply that stops it for now. All hands count the same, so the chance
        of winning is at least that share.
      </p>
      <p>
        These are estimates, usually good to about half a percent. The analysis can also miss a plan
        that General wouldn't think of. General looks a little better than it is, since the analysis
        thinks the same way.
      </p>
      <div className="buttons">
        <button type="button" className="button" onClick={onClose}>Close</button>
      </div>
    </Dialog>
  );
}

function MiniHand({ cards, drawn }: { cards: CardId[]; drawn: Set<CardId | undefined> }) {
  return (
    <div className="mini-hand">
      {sortHand(cards, "color").map((card) => <Card key={card} card={card} drawn={drawn.has(card)} />)}
    </div>
  );
}
