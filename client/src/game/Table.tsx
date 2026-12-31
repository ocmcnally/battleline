import { useState } from "react";
import { PHONE, useMedia } from "../lib/useMedia";
import type { CardId, Deck, Flag, Side, View } from "../protocol";
import { Card, cardName, TACTICS } from "./cards";
import type { Marks } from "./story";
import type { Turn } from "./useTurn";

interface Props {
  view: View;
  turn?: Turn;
  /** What to point out, normally the opponent's latest turn. */
  marks?: Marks;
  /** The Tactics card played in the turn that `marks` points out. */
  tactic?: CardId | null;
  /** Where a stronger move was possible, as `side:flag`. */
  advised?: Set<string>;
  /** Set for a moment when the opponent plays a Tactics card, to show it large. */
  announced?: CardId | null;
}

/** The nine Flags with both sides' cards, and the two decks at either end of the line. */
export function Table({ view, turn, marks, tactic, advised, announced }: Props) {
  const phone = useMedia(PHONE); // phones have no room at the ends; see `Decks`
  return (
    <section className="table" aria-label="Battle line">
      {!phone && <DeckPile deck="troops" view={view} turn={turn} />}
      {view.flags.map((flag, i) => (
        <FlagColumn key={i} index={i} flag={flag} turn={turn} marks={marks} advised={advised} />
      ))}
      {!phone && <DeckPile deck="tactics" view={view} turn={turn} />}
      {!phone && tactic && <div className="tactic-note"><Tactic card={tactic} /></div>}
      {announced && <div key={announced} className="announced" aria-hidden="true"><Tactic card={announced} /></div>}
    </section>
  );
}

function Tactic({ card }: { card: CardId }) {
  return (
    <div className="tactic-card">
      <Card card={card} />
      <p><b>{TACTICS[card].name}</b> {TACTICS[card].text}</p>
    </div>
  );
}

/** The decks as a row of their own, for phones. */
export function Decks({ view, turn }: { view: View; turn?: Turn }) {
  return (
    <div className="deck-row">
      <DeckPile deck="troops" view={view} turn={turn} />
      <DeckPile deck="tactics" view={view} turn={turn} />
    </div>
  );
}

/** Fog and Mud lie on the Flag itself; every other card lies on your side of it. */
const isEnvironment = (card: CardId | null) => card === "fog" || card === "mud";

function FlagColumn({
  index, flag, turn, marks, advised,
}: { index: number; flag: Flag; turn?: Turn; marks?: Marks; advised?: Set<string> }) {
  const [over, setOver] = useState(false);
  const open = turn?.flags.has(index) ?? false;
  const claimable = turn?.claims.has(index) ?? false;
  const environment = open && isEnvironment(turn!.placing);
  const className = [
    "flag-column",
    flag.claimed && `claimed-${flag.claimed}`,
    (flag.needs === 4 || flag.mine.cards.length > 3 || flag.theirs.cards.length > 3) && "four",
    open && "open",
    open && over && "over",
    marks?.struck.has(index) && "struck",
    advised?.has(`me:${index}`) && "advised-me",
    advised?.has(`opp:${index}`) && "advised-opp",
  ].filter(Boolean).join(" ");
  const markerClass = [
    "marker",
    (flag.fog === "opp" || flag.mud === "opp") && "cover-opp",
    (flag.fog === "me" || flag.mud === "me") && "cover-me",
    claimable && !open && "claimable",
    environment && "place-here",
  ].filter(Boolean).join(" ");
  const state = flag.claimed
    ? `, claimed by ${flag.claimed === "me" ? "you" : "your opponent"}`
    : `${flag.fog ? ", Fog" : ""}${flag.mud ? ", Mud" : ""}`;

  return (
    <div
      className={className}
      role="group"
      aria-label={`Flag ${index + 1}${state}`}
      onClick={open ? () => turn!.dropOn(index) : undefined}
      onDragOver={(e) => {
        if (!open) return;
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        turn?.dropOn(index);
      }}
    >
      <SideStack side="opp" index={index} flag={flag} turn={turn} marks={marks} />
      <div className={markerClass}>
        <Environment side="opp" index={index} flag={flag} turn={turn} marks={marks} />
        {flag.claimed && <span className="vacant" aria-hidden="true">{index + 1}</span>}
        <button
          type="button"
          className="pennant"
          disabled={!claimable && !open}
          onClick={(e) => {
            e.stopPropagation();
            if (open) turn!.dropOn(index);
            else turn!.claim(index);
          }}
          aria-label={open
            ? `Play ${cardName(turn!.placing!)} at Flag ${index + 1}. ${describeSides(flag)}`
            : `${claimable ? "Claim " : ""}Flag ${index + 1}${state}`}
        >
          <Pennant number={index + 1} />
          {claimable && !open && <span className="claim-label">Claim</span>}
        </button>
        <Environment side="me" index={index} flag={flag} turn={turn} marks={marks} />
      </div>
      <SideStack
        side="me" index={index} flag={flag} turn={turn} marks={marks}
        slot={open && !environment}
      />
    </div>
  );
}

export function Pennant({ number }: { number: number }) {
  return (
    <svg className="pennant-art" viewBox="0 0 40 44" aria-hidden="true">
      <path className="pole" d="M4 1h3.5v42H4z" />
      <path className="cloth" d="M7.5 3H39l-6 11.5L39 26H7.5z" />
      <text x="20.5" y="20.7" textAnchor="middle">{number}</text>
    </svg>
  );
}

function describeSides(flag: Flag): string {
  const list = (cards: CardId[]) => (cards.length ? cards.map(cardName).join(", ") : "no cards");
  return `Your side: ${list(flag.mine.cards)}. Opponent's side: ${list(flag.theirs.cards)}.`;
}

function SideStack({
  side, index, flag, turn, marks, slot,
}: { side: Side; index: number; flag: Flag; turn?: Turn; marks?: Marks; slot?: boolean }) {
  const { cards, formation } = side === "me" ? flag.mine : flag.theirs;
  // Later cards overlap earlier ones downwards, so every number stays visible on both sides.
  const shown = side === "me" ? cards : [...cards].reverse();
  const usable = (card: CardId) =>
    turn && ownsTargets(turn, side) && turn.canTarget({ flag: index, card });
  const gone = slot
    ? []
    : (marks?.gone ?? []).filter(
        (g) => g.flag === index && g.side === side && !cards.includes(g.card) && !isEnvironment(g.card),
      );
  const ghosts = gone.map(({ card }) => (
    <span key={card} className="card gone" role="img" aria-label={`${cardName(card)} was removed`}>
      <span className="face">{cardName(card)} gone</span>
    </span>
  ));
  return (
    <div className={`side ${side}`}>
      {side === "opp" && <FormationLabel formation={formation} />}
      <div className="stack">
        {side === "opp" && ghosts}
        {shown.map((card) => (
          <Card
            key={card}
            card={card}
            target={Boolean(usable(card))}
            selected={Boolean(usable(card)) && turn!.isTarget({ flag: index, card })}
            fresh={marks?.placed.has(`${index}:${card}`)}
            onClick={usable(card) ? () => turn!.aim({ flag: index, card }) : undefined}
          />
        ))}
        {slot && <span className="card slot" />}
        {side === "me" && ghosts}
      </div>
      {side === "me" && <FormationLabel formation={formation} />}
    </div>
  );
}

/** Redeploy aims at your own cards; Deserter and Traitor at your opponent's. */
function ownsTargets(turn: Turn, side: Side): boolean {
  return (turn.selected === "redeploy") === (side === "me");
}

function FormationLabel({ formation }: { formation: { name: string; total: number } | null }) {
  if (!formation) return <span className="formation" />;
  const [first, ...rest] = formation.name.split(" ");
  return (
    <span className={`formation ${formation.name.length > 10 ? "long" : ""}`} title={`${formation.name} ${formation.total}`}>
      <span className="name">
        {first}
        {rest.length > 0 && <span className="rest"> {rest.join(" ")}</span>}
      </span>{" "}
      <b>{formation.total}</b>
    </span>
  );
}

function Environment({
  side, index, flag, turn, marks,
}: { side: Side; index: number; flag: Flag; turn?: Turn; marks?: Marks }) {
  return (
    <span className={`environment ${side}`}>
      {(["fog", "mud"] as const).map((card) => {
        if (flag[card] !== side) return null;
        const usable =
          turn && ownsTargets(turn, side) && turn.canTarget({ flag: index, card });
        const aimed = usable && turn.isTarget({ flag: index, card });
        const fresh = marks?.placed.has(`${index}:${card}`) ? "fresh" : "";
        return usable ? (
          <button
            key={card}
            type="button"
            className={`env target ${aimed ? "selected" : ""}`}
            aria-pressed={aimed}
            onClick={(e) => {
              e.stopPropagation();
              turn.aim({ flag: index, card });
            }}
          >
            {cardName(card)}
          </button>
        ) : (
          <span key={card} className={`env ${fresh}`}>{cardName(card)}</span>
        );
      })}
    </span>
  );
}

function DeckPile({ deck, view, turn }: { deck: Deck; view: View; turn?: Turn }) {
  const count = view.decks[deck];
  const ready = turn?.decks.has(deck) ?? false;
  const known = view.known_top[deck];
  const label = deck === "troops" ? "Troops" : "Tactics";
  return (
    <button
      type="button"
      className={`deck ${deck} ${ready ? "ready" : ""} ${count === 0 ? "empty" : ""}`}
      disabled={!ready}
      onClick={() => turn!.draw(deck)}
      aria-label={`${ready ? "Draw from the " : ""}${label} deck, ${count} left${
        known.length ? `. Next card: ${cardName(known[0])}` : ""}`}
    >
      <span className="pile"><span className="count">{count}</span></span>
      <span className="deck-name">{ready ? `Draw ${label}` : label}</span>
      {known.length > 0 && <span className="known">Next: {cardName(known[0])}</span>}
    </button>
  );
}
