import { useState } from "react";
import type { CardId, Deck, Flag, View } from "../protocol";
import { Card, cardName } from "./cards";
import type { Turn } from "./useTurn";

interface Props {
  view: View;
  turn?: Turn;
  /** Cards the opponent touched on their last turn, as `flag:card`. */
  fresh?: Set<string>;
}

/** The nine Flags with both sides' cards, and the two decks at either end of the line. */
export function Table({ view, turn, fresh }: Props) {
  return (
    <section className="table" aria-label="Battle line">
      <DeckPile deck="troops" view={view} turn={turn} />
      {view.flags.map((flag, i) => (
        <FlagColumn key={i} index={i} flag={flag} turn={turn} fresh={fresh} />
      ))}
      <DeckPile deck="tactics" view={view} turn={turn} />
    </section>
  );
}

function FlagColumn({
  index, flag, turn, fresh,
}: { index: number; flag: Flag; turn?: Turn; fresh?: Set<string> }) {
  const [over, setOver] = useState(false);
  const open = turn?.flags.has(index) ?? false;
  const claimable = turn?.claims.has(index) ?? false;
  const className = [
    "flag-column",
    flag.claimed && `claimed-${flag.claimed}`,
    flag.needs === 4 && "four",
    open && "open",
    open && over && "over",
  ].filter(Boolean).join(" ");

  return (
    <div
      className={className}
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
      <SideStack side="opp" index={index} flag={flag} turn={turn} fresh={fresh} />
      <div className="marker">
        <Environment side="opp" index={index} flag={flag} turn={turn} />
        <button
          type="button"
          className={`pennant ${claimable ? "claimable" : ""}`}
          disabled={!claimable && !open}
          onClick={(e) => {
            e.stopPropagation();
            if (claimable) turn!.claim(index);
            else turn!.dropOn(index);
          }}
          aria-label={
            claimable
              ? `Claim Flag ${index + 1}`
              : open
                ? `Play at Flag ${index + 1}`
                : `Flag ${index + 1}${flag.claimed ? `, claimed by ${flag.claimed === "me" ? "you" : "your opponent"}` : ""}`
          }
        >
          <svg viewBox="0 0 32 44" aria-hidden="true">
            <path className="pole" d="M7 2h2.6v40H7z" />
            <path className="cloth" d="M9.6 4H30l-5.6 7.5L30 19H9.6z" />
          </svg>
          {claimable && <span className="claim-label">Claim</span>}
        </button>
        <span className="flag-number">{index + 1}</span>
        <Environment side="me" index={index} flag={flag} turn={turn} />
      </div>
      <SideStack side="me" index={index} flag={flag} turn={turn} fresh={fresh} />
    </div>
  );
}

function SideStack({
  side, index, flag, turn, fresh,
}: { side: "me" | "opp"; index: number; flag: Flag; turn?: Turn; fresh?: Set<string> }) {
  const { cards, formation } = side === "me" ? flag.mine : flag.theirs;
  // Later cards overlap earlier ones downwards, so every number stays visible on both sides.
  const shown = side === "me" ? cards : [...cards].reverse();
  const usable = (card: CardId) =>
    turn && ownsTargets(turn, side) && turn.canTarget({ flag: index, card });
  return (
    <div className={`side ${side}`}>
      {side === "opp" && <FormationLabel formation={formation} />}
      <div className="stack">
        {shown.map((card) => (
          <Card
            key={card}
            card={card}
            glow={Boolean(usable(card))}
            selected={Boolean(usable(card)) && turn!.isTarget({ flag: index, card })}
            fresh={fresh?.has(`${index}:${card}`)}
            onClick={usable(card) ? () => turn!.aim({ flag: index, card }) : undefined}
          />
        ))}
      </div>
      {side === "me" && <FormationLabel formation={formation} />}
    </div>
  );
}

/** Redeploy aims at your own cards; Deserter and Traitor at your opponent's. */
function ownsTargets(turn: Turn, side: "me" | "opp"): boolean {
  return (turn.selected === "redeploy") === (side === "me");
}

function FormationLabel({ formation }: { formation: { name: string; total: number } | null }) {
  if (!formation) return <span className="formation" />;
  return (
    <span className="formation">
      {formation.name} <b>{formation.total}</b>
    </span>
  );
}

function Environment({
  side, index, flag, turn,
}: { side: "me" | "opp"; index: number; flag: Flag; turn?: Turn }) {
  return (
    <span className={`environment ${side}`}>
      {(["fog", "mud"] as const).map((card) => {
        if (flag[card] !== side) return null;
        const usable =
          turn && ownsTargets(turn, side) && turn.canTarget({ flag: index, card });
        const aimed = usable && turn.isTarget({ flag: index, card });
        return usable ? (
          <button
            key={card}
            type="button"
            className={`env glow ${aimed ? "selected" : ""}`}
            onClick={(e) => {
              e.stopPropagation();
              turn.aim({ flag: index, card });
            }}
          >
            {cardName(card)}
          </button>
        ) : (
          <span key={card} className="env">{cardName(card)}</span>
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
    <div className={`deck ${deck}`}>
      <button
        type="button"
        className={`pile ${ready ? "ready" : ""} ${count === 0 ? "empty" : ""}`}
        disabled={!ready}
        onClick={() => turn!.draw(deck)}
        aria-label={`${ready ? "Draw from" : ""} ${label} deck, ${count} left`}
      >
        <span className="back" />
        <span className="count">{count}</span>
      </button>
      <span className="deck-name">{label}</span>
      {known.length > 0 && (
        <span className="known" title="You put this card back with your Scout">
          Next: {cardName(known[0])}
        </span>
      )}
    </div>
  );
}
