import type { ReactNode } from "react";
import type { CardId } from "../protocol";
import { FIGURES, TACTICS_FIGURES } from "./figures";

export const COLORS = ["red", "orange", "yellow", "green", "blue", "purple"] as const;
export type Color = (typeof COLORS)[number];

const TROOP_NAMES = [
  "Skirmishers", "Peltasts", "Javelineers", "Hoplites", "Phalangists",
  "Hypaspists", "Light Cavalry", "Heavy Cavalry", "Chariots", "Elephants",
];

interface Tactic {
  name: string;
  /** What stands where a Troop card has its number. */
  mark: ReactNode;
  text: string;
}

const icon = (d: string) => (
  <svg viewBox="0 0 24 24" aria-hidden="true">
    <path d={d} fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="square" />
  </svg>
);

export const TACTICS: Record<string, Tactic> = {
  alexander: {
    name: "Alexander",
    mark: "A",
    text: "Leader. Any color and value, decided when the Flag is resolved. One Leader per player.",
  },
  darius: {
    name: "Darius",
    mark: "D",
    text: "Leader. Any color and value, decided when the Flag is resolved. One Leader per player.",
  },
  companion_cavalry: {
    name: "Companion Cavalry",
    mark: "8",
    text: "An 8 of any color, decided when the Flag is resolved.",
  },
  shield_bearers: {
    name: "Shield Bearers",
    mark: "1–3",
    text: "A 1, 2 or 3 of any color, decided when the Flag is resolved.",
  },
  fog: {
    name: "Fog",
    mark: icon("M3 7h12M8 12h13M3 17h14"),
    text: "Formations don't count at this Flag. The higher total wins.",
  },
  mud: {
    name: "Mud",
    mark: icon("M4 4v16M9.3 4v16M14.7 4v16M20 4v16"),
    text: "This Flag now needs four cards on each side.",
  },
  scout: {
    name: "Scout",
    mark: icon("M12 3v12M7 10l5 5 5-5M4 20h16"),
    text: "Draw three cards from either deck, then put any two from your hand back on top.",
  },
  redeploy: {
    name: "Redeploy",
    mark: icon("M4 8h14M14 4l4 4-4 4M20 16H6"),
    text: "Move one of your cards to another Flag, or discard it.",
  },
  deserter: {
    name: "Deserter",
    mark: icon("M5 5l14 14M19 5L5 19"),
    text: "Discard one of your opponent's cards from an unclaimed Flag.",
  },
  traitor: {
    name: "Traitor",
    mark: icon("M12 3v14M6 12l6 6 6-6M5 3h14"),
    text: "Take one of your opponent's Troop cards and place it on your own side.",
  },
};

/** A shape for each color, so that color is never the only cue. */
const EMBLEMS: Record<Color, string> = {
  red: "M12 3 21 12 21 18 12 9 3 18 3 12Z",
  orange: "M12 4a8 8 0 1 0 .01 0ZM12 9a3 3 0 1 1-.01 0Z",
  yellow: "M12 2 14.8 9.2 22 12 14.8 14.8 12 22 9.2 14.8 2 12 9.2 9.2Z",
  green: "M4 20C4 9 10 4 20 4 20 15 14 20 4 20Z",
  blue: "M2 9q5-6 10 0t10 0v6q-5 6-10 0t-10 0Z",
  purple: "M9 3h6v6h6v6h-6v6H9v-6H3V9h6Z",
};

export interface Troop {
  color: Color;
  value: number;
}

export function parseTroop(card: CardId): Troop | null {
  const [color, value] = card.split("-");
  return value ? { color: color as Color, value: Number(value) } : null;
}

export function cardName(card: CardId): string {
  const troop = parseTroop(card);
  if (!troop) return TACTICS[card].name;
  return `${troop.color[0].toUpperCase()}${troop.color.slice(1)} ${troop.value}`;
}

export function cardHint(card: CardId): string {
  const troop = parseTroop(card);
  if (troop) return `${cardName(card)}, ${TROOP_NAMES[troop.value - 1]}`;
  return `${TACTICS[card].name}: ${TACTICS[card].text}`;
}

/** Sorted by color then value, with Tactics cards at the end. */
export function sortHand(hand: CardId[], by: "color" | "value"): CardId[] {
  const key = (card: CardId) => {
    const troop = parseTroop(card);
    if (!troop) return 10_000 + Object.keys(TACTICS).indexOf(card);
    const color = COLORS.indexOf(troop.color);
    return by === "color" ? color * 100 + troop.value : troop.value * 100 + color;
  };
  return [...hand].sort((a, b) => key(a) - key(b));
}

function Emblem({ color }: { color: Color }) {
  return (
    <svg className="emblem" viewBox="0 0 24 24" aria-hidden="true">
      <path d={EMBLEMS[color]} fill="currentColor" fillRule="evenodd" />
    </svg>
  );
}

function Figure({ children }: { children: ReactNode }) {
  return <svg className="figure" viewBox="0 0 48 48" fill="currentColor" aria-hidden="true">{children}</svg>;
}

export function CardFace({ card }: { card: CardId }) {
  const troop = parseTroop(card);
  if (!troop) {
    const tactic = TACTICS[card];
    const figure = TACTICS_FIGURES[card];
    return (
      <span className={`face tactic ${figure ? "" : "order"}`}>
        <span className="value">{tactic.mark}</span>
        {figure && <Figure>{figure}</Figure>}
        <span className="card-name">{tactic.name}</span>
      </span>
    );
  }
  return (
    <span className={`face troop ${troop.color}`}>
      <span className="value">{troop.value}</span>
      <Emblem color={troop.color} />
      <Figure>{FIGURES[troop.value]}</Figure>
      <span className="card-name">{TROOP_NAMES[troop.value - 1]}</span>
    </span>
  );
}

/** A card mentioned in a sentence. */
export function CardToken({ card }: { card: CardId }) {
  const troop = parseTroop(card);
  if (!troop) return <b>{cardName(card)}</b>;
  return (
    <span className={`token troop ${troop.color}`}>
      <span className="sr-only">{cardName(card)}</span>
      <span aria-hidden="true">{troop.value}</span>
      <Emblem color={troop.color} />
    </span>
  );
}

interface CardProps {
  card: CardId;
  onClick?: () => void;
  selected?: boolean;
  /** Can be aimed at with the selected Tactics card. */
  target?: boolean;
  fresh?: boolean;
  dim?: boolean;
  /** Drawn on your own latest turn. */
  drawn?: boolean;
  onDragStart?: () => void;
  onDragEnd?: () => void;
}

/** A card on the table or in the hand. It is a button only when it can be used. */
export function Card({
  card, onClick, selected, target, fresh, dim, drawn, onDragStart, onDragEnd,
}: CardProps) {
  const className = [
    "card", selected && "selected", target && "target", fresh && "fresh", dim && "dim", drawn && "drawn",
  ].filter(Boolean).join(" ");
  const label = `${cardHint(card)}${fresh ? ". Just played" : ""}${drawn ? ". Just drawn" : ""}`;
  if (!onClick) {
    return (
      <span className={className} data-card={card} title={cardHint(card)} role="img" aria-label={label}>
        <CardFace card={card} />
      </span>
    );
  }
  return (
    <button
      type="button"
      className={className}
      data-card={card}
      title={cardHint(card)}
      aria-label={label}
      aria-pressed={selected}
      onClick={(e) => {
        e.stopPropagation();
        onClick();
      }}
      draggable={Boolean(onDragStart)}
      onDragStart={(e) => {
        e.dataTransfer.setData("text/plain", card);
        e.dataTransfer.effectAllowed = "move";
        onDragStart?.();
      }}
      onDragEnd={onDragEnd}
    >
      <CardFace card={card} />
    </button>
  );
}
