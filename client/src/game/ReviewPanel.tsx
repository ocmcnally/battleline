import { useEffect, useMemo, useRef, type ReactNode } from "react";
import type { GameEvent, Review, Side, Verdict } from "../protocol";
import { CardToken, cardName, parseTroop } from "./cards";
import { GRADE_NAMES, type Grade, GradeMark, gradeOf, GRADES, isFlaw, percent } from "./grades";
import { Lines } from "./Lines";
import { describeTurn } from "./story";

export type Tab = "summary" | "moves";
type Names = Record<Side, string>;

/** Percent of winning chance given away per turn, on average, in games between the bots: see `training/check_analysis.py`. */
const TYPICAL = { General: 0.1, Veteran: 1.7, Recruit: 2.3 };

/** Everything a turn gave away. */
interface TurnVerdict {
  turn: number;
  by: Side;
  loss: number;
  grade: Grade;
}

const whole = (chance: number) => Math.round(chance * 100);
const tenths = (chance: number) => Math.round(chance * 1000) / 1000;

export function byTurn(moves: Verdict[]): Map<number, TurnVerdict> {
  const turns = new Map<number, TurnVerdict>();
  for (const { turn, by } of moves) {
    if (turns.has(turn)) continue;
    const verdicts = moves.filter((v) => v.turn === turn);
    turns.set(turn, { turn, by, loss: verdicts.reduce((sum, v) => sum + v.loss, 0), grade: gradeOf(verdicts) });
  }
  return turns;
}

export function ReviewPanel({
  tab, onTab, turns, review, error, names, at, onChoose, onExplain, onClose,
}: {
  tab: Tab;
  onTab: (tab: Tab) => void;
  turns: GameEvent[][];
  review: Review | null;
  error: string | null;
  names: Names;
  at: number;
  onChoose: (turn: number) => void;
  onExplain: () => void;
  onClose: () => void;
}) {
  const graded = useMemo(() => byTurn(review?.moves ?? []), [review]);
  const working = !error && (!review || review.progress < 1);
  const nothing =
    at === 0 ? "Choose a turn to see them."
    : turns[at - 1]?.every((e) => e.kind === "resign" || e.kind === "timeout") ? "The game ended here, without a move."
    : working ? "This turn hasn't been analysed yet."
    : "There was no choice to make.";
  return (
    <aside className="review-panel" aria-label="Review">
      <header>
        {(["summary", "moves"] as const).map((name) => (
          <button key={name} type="button" className="tab" aria-pressed={tab === name} onClick={() => onTab(name)}>
            {name === "summary" ? "Summary" : "Moves"}
          </button>
        ))}
        <button type="button" className="text-button close" onClick={onClose}>Close</button>
      </header>
      {error && <p className="error">The analysis has stopped. {error}</p>}
      {working && <p role="status">Analysing… {Math.round((review?.progress ?? 0) * 100)}%{tab === "summary" && graded.size > 0 && ". So far:"}</p>}
      {tab === "moves" ? (
        <>
          <Moves turns={turns} graded={graded} names={names} at={at} onChoose={onChoose} />
          <Lines verdicts={review?.moves.filter((v) => v.turn === at - 1) ?? []} names={names} nothing={nothing} />
        </>
      ) : (
        review && graded.size > 0 && (
          <div className="overview">
            <Summary turns={turns} review={review} working={working} graded={graded} names={names} onChoose={onChoose} />
            <p className="more">
              <button type="button" className="text-button" onClick={onExplain}>How the analysis works</button>
              <a className="text-button" href="#/statistics">General statistics</a>
            </p>
          </div>
        )
      )}
    </aside>
  );
}

/** Both players' turns side by side, whoever began on the left. */
function Moves({
  turns, graded, names, at, onChoose,
}: { turns: GameEvent[][]; graded: Map<number, TurnVerdict>; names: Names; at: number; onChoose: (turn: number) => void }) {
  const current = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    current.current?.scrollIntoView({ block: "nearest" }); // returns a promise in some browsers
  }, [at]);
  const first = turns[0]?.[0].by ?? "me";
  const second = first === "me" ? "opp" : "me";
  const cell = (n: number) => {
    const turn = turns[n];
    if (!turn) return <span />;
    const verdict = graded.get(n);
    const grade = verdict?.grade;
    const now = at === n + 1;
    return (
      <button type="button" ref={now ? current : undefined} aria-current={now ? "step" : undefined} onClick={() => onChoose(n + 1)}>
        <span className="what">{brief(turn)}</span>
        {grade && (
          <span className={`mark ${isFlaw(verdict.loss) ? "flaw" : ""}`} title={GRADE_NAMES[grade]}>
            {verdict.loss > 0 && percent(verdict.loss)}
            <GradeMark grade={grade} />
            <span className="sr-only">{GRADE_NAMES[grade]}</span>
          </span>
        )}
      </button>
    );
  };
  return (
    <div className="moves">
      <div className="names"><span /><b>{names[first]}</b><b>{names[second]}</b></div>
      <ol>
        {Array.from({ length: Math.ceil(turns.length / 2) }, (_, i) => (
          <li key={i}><span className="number">{i + 1}</span>{cell(2 * i)}{cell(2 * i + 1)}</li>
        ))}
      </ol>
    </div>
  );
}

/** A turn in as few words as possible: the card, where it went, and any Flag claimed. */
function brief(turn: GameEvent[]): ReactNode {
  const e = turn.find((x) => !["claim", "draw", "return", "end"].includes(x.kind));
  const to = turn.find((x) => x.kind === "place")?.flag;
  const claims = turn.filter((x) => x.kind === "claim").map((x) => x.flag! + 1);
  const at = (flag: number | undefined) => flag !== undefined && <span className="at">{flag + 1}</span>;
  return (
    <>
      {e?.kind === "play" && <><CardToken card={e.card!} /> {at(e.flag)}</>}
      {e && ["scout", "redeploy", "deserter", "traitor"].includes(e.kind) && <><b>{cardName(e.kind)}</b> {at(to ?? e.flag)}</>}
      {e?.kind === "pass" && "Pass"}
      {e?.kind === "resign" && "Resigned"}
      {e?.kind === "timeout" && "Out of time"}
      {claims.length > 0 && <span className="won">Claims {claims.join(", ")}</span>}
    </>
  );
}

const KINDS = ["Troop cards", "Tactics cards", "Choosing a deck", "Missed claims", "Passing"] as const;

function kindOf(v: Verdict, event: GameEvent): (typeof KINDS)[number] {
  if (v.better[0]?.kind === "claim") return "Missed claims";
  if (event.kind === "draw") return "Choosing a deck";
  if (event.kind === "pass" || event.kind === "end") return "Passing";
  return event.kind === "play" && parseTroop(event.card!) ? "Troop cards" : "Tactics cards";
}

/** How both players did over the whole game. */
function Summary({
  turns, review, working, graded, names, onChoose,
}: {
  turns: GameEvent[][];
  review: Review;
  /** Whether more is to come. Averages are then over the turns graded so far. */
  working: boolean;
  graded: Map<number, TurnVerdict>;
  names: Names;
  onChoose: (turn: number) => void;
}) {
  const { moves } = review;
  const events = turns.flat();
  const all = [...graded.values()];
  const of = (side: Side) => all.filter((t) => t.by === side);
  const lost = (list: { loss: number }[]) => list.reduce((sum, t) => sum + t.loss, 0);
  const played = (side: Side) => (working ? of(side) : turns.filter((t) => t[0].by === side)).length;
  const perTurn = (side: Side) => (lost(of(side)) / Math.max(1, played(side))) * 100;
  const kinds = KINDS.map((kind) => {
    const sum = (side: Side) =>
      moves.filter((v) => v.by === side && kindOf(v, events[v.event]) === kind).reduce((n, v) => n + v.loss, 0);
    return { kind, me: tenths(sum("me")), opp: tenths(sum("opp")) };
  }).filter((k) => k.me || k.opp);
  const total = (side: Side) => kinds.reduce((n, k) => n + k[side], 0); // of the rounded rows, so that they add up
  const costly = of("me").filter((t) => isFlaw(t.loss)).sort((a, b) => b.loss - a.loss).slice(0, 3);
  const scale = [
    { name: "You", value: perTurn("me"), player: true },
    { name: names.opp, value: perTurn("opp"), player: true },
    ...Object.entries(TYPICAL).map(([name, value]) => ({ name: `${name}, average`, value, player: false })),
  ].sort((a, b) => a.value - b.value);
  const longest = Math.max(...scale.map((s) => s.value), 0.1);
  const heads = <><th scope="col">You</th><th scope="col">{names.opp}</th></>;
  return (
    <>
      {!working && <p className="lead">{judgement(perTurn("me"), perTurn("opp"), names.opp)}</p>}
      <section>
        <h3>Winning chance given away per turn</h3>
        <ul className="scale">
          {scale.map((s) => (
            <li key={s.name} className={s.player ? "here" : ""}>
              <span>{s.name}</span>
              <i style={{ width: `${(s.value / longest) * 100}%` }} />
              <b>{s.value.toFixed(1)}%</b>
            </li>
          ))}
        </ul>
      </section>
      <table>
        <thead><tr><th scope="col">Turns</th>{heads}</tr></thead>
        <tbody>
          {GRADES.map((grade) => (
            <tr key={grade}>
              <th scope="row"><GradeMark grade={grade} /> {GRADE_NAMES[grade]}</th>
              {(["me", "opp"] as const).map((side) => <td key={side}>{of(side).filter((t) => t.grade === grade).length}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      {kinds.length > 0 && (
        <table>
          <thead><tr><th scope="col">Given away by</th>{heads}</tr></thead>
          <tbody>
            {kinds.map((k) => <tr key={k.kind}><th scope="row">{k.kind}</th><td>{percent(k.me)}</td><td>{percent(k.opp)}</td></tr>)}
            <tr className="total"><th scope="row">Total</th><td>{percent(total("me"))}</td><td>{percent(total("opp"))}</td></tr>
          </tbody>
        </table>
      )}
      <Luck review={review} events={events} names={names} onChoose={onChoose} />
      {costly.length > 0 && (
        <section>
          <h3>Your costliest turns</h3>
          <ol className="costly">
            {costly.map((t) => (
              <li key={t.turn}>
                <button type="button" onClick={() => onChoose(t.turn + 1)}>
                  <GradeMark grade={t.grade} /> <b>{percent(t.loss)}</b>
                  <span>You {describeTurn(turns[t.turn].filter((e) => e.kind !== "draw"))}</span>
                </button>
              </li>
            ))}
          </ol>
        </section>
      )}
    </>
  );
}

const signed = (n: number) => (n > 0 ? `+${n}%` : n < 0 ? `−${-n}%` : "0%");

/** Who the cards favored. Everything counts from my side: their bad draws are my good luck. */
function Luck({
  review, events, names, onChoose,
}: { review: Review; events: GameEvent[]; names: Names; onChoose: (turn: number) => void }) {
  const drawn = (side: Side) => review.draws.filter((d) => d.by === side);
  const sum = (side: Side) => whole(drawn(side).reduce((n, d) => n + d.luck, 0));
  const deal = whole(review.deal_luck ?? 0);
  const total = deal + sum("me") - sum("opp");
  const size = Math.abs(total) < 10 ? 0 : Math.abs(total) < 25 ? 1 : 2;
  const best = [...drawn("me")].sort((a, b) => b.luck - a.luck);
  const picks = best.length > 1 ? [["Your luckiest draw", best[0]], ["Your unluckiest draw", best.at(-1)!]] as const : [];
  return (
    <section>
      <h3>Luck</h3>
      <p>
        {size === 0
          ? "The cards were about even."
          : `The cards ${size === 1 ? "slightly" : "clearly"} favored ${total > 0 ? "you" : names.opp}.`}
      </p>
      <table>
        <tbody>
          <tr><th scope="row">Opening hands</th><td>{signed(deal)}</td></tr>
          <tr><th scope="row">Your draws</th><td>{signed(sum("me"))}</td></tr>
          <tr><th scope="row">{names.opp}'s draws</th><td>{signed(-sum("opp"))}</td></tr>
          <tr className="total"><th scope="row">In your favor</th><td>{signed(total)}</td></tr>
        </tbody>
      </table>
      <ul className="costly">
        {picks.map(([label, d]) => (
          <li key={label}>
            <button type="button" onClick={() => onChoose(d.turn + 1)}>
              <b>{signed(whole(d.luck))}</b> <span>{label}: <CardToken card={events[d.event].card!} /></span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** How I played, next to the bots' average and to my opponent. */
function judgement(me: number, opp: number, name: string): string {
  const [level] = Object.entries(TYPICAL).sort((a, b) => Math.abs(a[1] - me) - Math.abs(b[1] - me))[0];
  const usual =
    me > TYPICAL.Recruit * 1.5
      ? "You gave away more than Recruit does on average"
      : `You played about as accurately as ${level} does on average`;
  if (Math.abs(me - opp) < 0.3) return `${usual}. In this game, you and ${name} were equally accurate.`;
  return `${usual}. In this game, ${me < opp ? `you were more accurate than ${name}` : `${name} was more accurate than you`}.`;
}
