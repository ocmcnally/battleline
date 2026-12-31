import { Fragment, type ReactNode } from "react";
import type { CardId, Side, Why as Fact } from "../protocol";
import { CardToken } from "./cards";
import { percent } from "./grades";
import { describeTurn } from "./story";

const flag = (index: number) => `Flag ${index + 1}`;

/** Counted over 200 games, so a tenth of a percent would claim too much. */
const roughly = (share: number) => `${Math.round(share * 100)}%`;

/** "red 1", "red 1 or red 2": the last two joined by a word. */
const list = (cards: CardId[], word: "and" | "or") =>
  cards.map((card, i) => (
    <Fragment key={card}>
      {i > 0 && (i === cards.length - 1 ? ` ${word} ` : ", ")}
      <CardToken card={card} />
    </Fragment>
  ));

/** What sets a move apart, in a sentence or two. Every one of them was worked out or counted by the server. */
export function Why({ facts, by, names }: { facts: Fact[]; by: Side; names: Record<Side, string> }) {
  const [a, b] = facts;
  if (a?.kind === "prepares" && b?.kind === "prepares" && !a.card && !b.card && String(a.cards) === String(b.cards)) {
    return (
      <span className="why">
        It threatens to claim {flag(a.flag)} or {flag(b.flag)} next turn{a.cards.length > 0 && <> with {list(a.cards, "or")}</>}.
      </span>
    );
  }
  return (
    <span className="why">
      {facts.map((fact, i) => <span key={i}>{i > 0 && " "}{sentence(fact, by, names.opp)}</span>)}
    </span>
  );
}

function sentence(w: Fact, by: Side, name: string): ReactNode {
  const mine = by === "me";
  const player = mine ? "you" : name;
  const other = mine ? name : "you";
  const formation = "formation" in w && (w.formation === "Total" ? "total" : w.formation); // in Fog
  const hands = (w: { hands: number; of: number }) =>
    `${w.hands.toLocaleString("en")} of ${w.of.toLocaleString("en")} possible hands (${percent(w.hands / w.of)})`;
  switch (w.kind) {
    case "forced": {
      const plan = w.plan.length > 0 && <>: {describeTurn(w.plan, true)}</>;
      if (w.hands === w.of) return <>This wins next turn, whatever {other} {mine ? "holds" : "hold"}{plan}.</>;
      return <>This wins next turn against {hands(w)}, whatever {other} {mine ? "does" : "do"}{plan}.</>;
    }
    case "danger":
      return w.hands === w.of ? <>After this, {other} can win at once.</> : <>After this, {other} can win at once with {hands(w)}.</>;
    case "wins":
      return w.how === "row" ? "That makes three Flags in a row, which wins the game." : "That is a fifth Flag, which wins the game.";
    case "proves":
      return <>With <CardToken card={w.card} /> on the table, nothing left can beat {mine ? "your" : "their"} side of {flag(w.flag)}.</>;
    case "safe":
      return (
        <>
          No Troop card {other} could hold beats this {formation} at {flag(w.flag)}
          {w.held.length > 0 && <>: {player} {mine ? "hold" : "holds"} {list(w.held, "and")}</>}.
          {w.tactics > 0 && <> A Tactics card could still take it, in {percent(w.tactics)} of possible hands.</>}
        </>
      );
    case "prepares":
      return (
        <>
          {w.card ? <>With <CardToken card={w.card} /> on the table, {player} {mine ? "threaten" : "threatens"}</> : "It threatens"} to claim {flag(w.flag)} next turn
          {w.cards.length > 0 && <> with {list(w.cards, "or")}</>}.
        </>
      );
    case "beatable":
      return (
        <>
          It completes a {formation} at {flag(w.flag)}, but {other} could still take it with {list(w.cards, "or")}, and
          would have {w.cards.length > 1 ? "one of them" : "it"} in {percent(w.chance)} of possible hands.
        </>
      );
    case "exposed":
      return (
        <>
          {mine ? name : "You"} could claim {flag(w.flag)} next turn in {percent(w.chance)} of possible
          hands, instead of {percent(w.instead)}.
        </>
      );
    case "weakens":
      return <>At {flag(w.flag)}, {other} can now make a {w.best} at best, not a {w.was}.</>;
    case "reopens":
      return <>No Troop card could have won {flag(w.flag)} any more, and now one can.</>;
    case "gives_up":
      return <>No Troop card can win {flag(w.flag)} for {player} after this.</>;
    case "wins_flag":
      if (w.chance === 1) return <>After the other move, {player} {mine ? "win" : "wins"} {flag(w.flag)} only {roughly(w.instead)} of the time.</>;
      return (
        <>
          Played on from here, {player} {mine ? "win" : "wins"} {flag(w.flag)} {roughly(w.chance)} of the time instead
          of {roughly(w.instead)}.
        </>
      );
  }
}
