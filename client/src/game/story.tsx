import { Fragment, type ReactNode } from "react";
import type { CardId, GameEvent, Side } from "../protocol";
import { CardToken, cardName, parseTroop } from "./cards";

/** Consecutive actions by one player, oldest first. */
export function turnsOf(events: GameEvent[]): GameEvent[][] {
  const turns: GameEvent[][] = [];
  for (const e of events) {
    const last = turns.at(-1);
    if (last && last[0].by === e.by) last.push(e);
    else turns.push([e]);
  }
  return turns;
}

export function latestTurn(events: GameEvent[], by: Side): GameEvent[] {
  return turnsOf(events).filter((t) => t[0].by === by).at(-1) ?? [];
}

const flag = (index: number | undefined) => `Flag ${index! + 1}`;

type Step = Omit<GameEvent, "by">;

/**
 * One turn as a sentence without its subject: "played X at Flag 3 and drew Y", or as advice,
 * "play X at Flag 3".
 */
export function describeTurn(turn: Step[], advice = false): ReactNode {
  const verb = (past: string, plain: string) => (advice ? plain : past);
  const parts: ReactNode[] = [];
  for (let i = 0; i < turn.length; i++) {
    const e = turn[i];
    const card = e.card && <CardToken card={e.card} />;
    const target = e.target && <CardToken card={e.target} />;
    const next = turn[i + 1];
    switch (e.kind) {
      case "play":
        parts.push(<>{verb("played", "play")} {card} at {flag(e.flag)}</>);
        break;
      case "redeploy":
      case "traitor": {
        const moved = next?.kind === "place" ? <> to {flag(next.flag)}</> : null;
        const discarded = next?.kind === "discard";
        if (moved || discarded) i++;
        const purpose = e.kind === "traitor" ? "take" : discarded ? "discard" : "move";
        parts.push(
          <>{verb("used", "use")} <b>{cardName(e.kind)}</b> to {purpose} {target} from {flag(e.flag)}{moved}</>,
        );
        break;
      }
      case "place":
        parts.push(<>{verb("placed", "place")} {card} at {flag(e.flag)}</>);
        break;
      case "discard":
        parts.push(<>{verb("discarded", "discard")} {card}</>);
        break;
      case "deserter":
        parts.push(<>{verb("used", "use")} <b>Deserter</b> to discard {target} from {flag(e.flag)}</>);
        break;
      case "scout": {
        const drawn: Step[] = [];
        while (turn[i + 1]?.kind === "draw" && drawn.length < 3) drawn.push(turn[++i]);
        parts.push(<>{verb("sent", "send")} the <b>Scout</b>{drawn.length > 0 && <> for {listCards(drawn)}</>}</>);
        break;
      }
      case "claim":
        parts.push(<b>{verb("claimed", "claim")} {flag(e.flag)}</b>);
        break;
      case "draw":
      case "return": {
        const run = [e];
        while (turn[i + 1]?.kind === e.kind) run.push(turn[++i]);
        parts.push(<>{e.kind === "draw" ? verb("drew", "draw") : "put back"} {listCards(run)}</>);
        break;
      }
      case "pass":
        parts.push(verb("passed", "pass"));
        break;
      case "end":
        parts.push(verb("drew nothing", "end the turn"));
        break;
      case "resign":
        parts.push("resigned");
        break;
      case "timeout":
        parts.push("ran out of time");
        break;
      case "abandon":
        parts.push("left the game for a day");
        break;
    }
  }
  return join(parts);
}

/** Cards by name when we may see them, otherwise how many came from each deck. */
function listCards(events: Step[]): ReactNode {
  if (events.every((e) => e.card)) {
    return join(events.map((e) => <CardToken card={e.card!} />));
  }
  const parts: string[] = [];
  for (const [deck, name] of [["troops", "Troop"], ["tactics", "Tactics"]] as const) {
    const n = events.filter((e) => e.deck === deck).length;
    if (n) parts.push(`${["", "a", "two", "three"][n]} ${name} card${n > 1 ? "s" : ""}`);
  }
  return join(parts);
}

function join(parts: ReactNode[]): ReactNode {
  return parts.map((part, i) => (
    <Fragment key={i}>
      {i > 0 && (i === parts.length - 1 ? " and " : ", ")}
      {part}
    </Fragment>
  ));
}

/** The Tactics card played in a turn, if any. */
export function tacticIn(turn: GameEvent[]): CardId | null {
  for (const e of turn) {
    if (e.kind === "play" && e.card && !parseTroop(e.card)) return e.card;
    if (["scout", "redeploy", "deserter", "traitor"].includes(e.kind)) return e.kind;
  }
  return null;
}

/** Where a turn touched the table, so the table can point it out. */
export interface Marks {
  /** Flags a Tactics card was played at or changed. */
  struck: Set<number>;
  /** `flag:card` for cards put down. */
  placed: Set<string>;
  /** Cards that left one side of a Flag. */
  gone: { flag: number; side: Side; card: CardId }[];
}

export function marksOf(turn: GameEvent[]): Marks {
  const marks: Marks = { struck: new Set(), placed: new Set(), gone: [] };
  const tactic = tacticIn(turn);
  for (const e of turn) {
    if (tactic && e.flag !== undefined && e.kind !== "claim") marks.struck.add(e.flag);
    if ((e.kind === "play" || e.kind === "place") && e.card) marks.placed.add(`${e.flag}:${e.card}`);
    if ((e.kind === "redeploy" || e.kind === "deserter" || e.kind === "traitor") && e.target) {
      const other = e.by === "me" ? "opp" : "me";
      marks.gone.push({ flag: e.flag!, side: e.kind === "redeploy" ? e.by : other, card: e.target });
    }
  }
  return marks;
}
