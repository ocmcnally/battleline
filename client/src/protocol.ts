/** What the server sends. The client holds no rules: it offers exactly the actions in `legal`. */

export type Side = "me" | "opp";
export type Deck = "troops" | "tactics";
/** `red-7` for Troops, or a Tactics name such as `companion_cavalry`. */
export type CardId = string;

export type Phase =
  | "play" | "redeploy_to" | "traitor_to" | "scout_draw" | "scout_return" | "draw" | "over";

export interface Action {
  id: number;
  kind:
    | "play" | "scout" | "redeploy" | "deserter" | "traitor" | "place" | "discard"
    | "draw" | "return" | "claim" | "pass" | "end";
  card?: CardId;
  target?: CardId;
  flag?: number;
  deck?: Deck;
}

export interface Formation {
  cards: CardId[];
  formation: { name: string; total: number } | null;
}

export interface Flag {
  needs: number;
  claimed: Side | null;
  fog: Side | null;
  mud: Side | null;
  mine: Formation;
  theirs: Formation;
}

export interface View {
  phase: Phase;
  turn: Side | null;
  winner: Side | null;
  drawn_game: boolean;
  ply: number;
  advanced: boolean;
  flags: Flag[];
  hand: CardId[];
  opp_hand: { troops: number; tactics: number };
  /** Present only once the game is over. */
  opp_cards?: CardId[];
  decks: Record<Deck, number>;
  known_top: Record<Deck, CardId[]>;
  discards: { mine: CardId[]; theirs: CardId[] };
  tactics_played: Record<Side, number>;
  held: CardId | null;
  scout_left: number;
  legal: Action[];
}

export interface GameEvent {
  by: Side;
  kind: Action["kind"] | "resign" | "timeout" | "abandon";
  card?: CardId;
  target?: CardId;
  flag?: number;
  from?: number;
  deck?: Deck;
}

export type Category = "bullet" | "blitz" | "rapid";

export interface Terms {
  time_ms: number | null;
  increment_ms: number;
  rated: boolean;
  advanced: boolean;
  category: Category | null;
}

export interface Rating {
  rating: number;
  /** Too few games to mean much. */
  provisional: boolean;
  /** Set for bots: the true value should lie within this distance 19 times out of 20. */
  margin?: number;
}

/** A rating against the computer. */
export interface ComputerRating extends Rating {
  games: number;
}

export interface ComputerRatings {
  me: ComputerRating | null;
  /** By level. A bot nobody has measured yet has none. */
  bots: Record<string, ComputerRating | null>;
}

export interface Ranked extends Rating {
  name: string;
  games: number;
  bot?: boolean;
  me?: boolean;
}

interface RoomBase {
  room: string;
  terms: Terms;
  names: { me: string; opp: string | null };
  bot: boolean;
  opp_present: boolean;
}

export interface WaitingRoom extends RoomBase {
  status: "waiting";
}

export interface ActiveRoom extends RoomBase {
  status: "playing" | "over";
  /** Number of actions so far; sent back with each action so stale clicks are refused. */
  at: number;
  game_number: number;
  view: View;
  events: GameEvent[];
  points: Record<Side, number>;
  rematch: Record<Side, boolean>;
  ratings: Record<Side, Rating | null>;
  /** After a rated game. Bots have no change of their own. */
  rating_changes: Record<Side, { before: Rating; after: Rating } | null> | null;
  clock: Record<Side, number> | null;
}

export type RoomState = WaitingRoom | ActiveRoom;

export type ServerMessage =
  | ({ type: "state" } & RoomState)
  | { type: "error"; message: string }
  | { type: "gone"; message: string }
  | { type: "pong" };

export interface OpenTable extends Terms {
  room: string;
  creator: string;
  rating: Rating | null;
}

/** The table before each turn so far, as this player saw it. */
export interface Past {
  game_number: number;
  frames: View[];
}

/** A finished game: the table before each turn and at the end, with both hands. */
export interface Replay {
  names: { me: string; opp: string };
  frames: View[];
  events: GameEvent[];
}

/** Something that tells one move from another. The player is the one who moved. */
export type Why =
  /** Against so many of the opponent's possible hands, the player wins next turn; `plan` is how. */
  | { kind: "forced"; hands: number; of: number; plan: Omit<GameEvent, "by">[] }
  /** So many of the possible hands let the opponent win at once. */
  | { kind: "danger"; hands: number; of: number }
  | { kind: "wins"; how: "row" | "five" }
  /** Seeing the card on the table is what proves another Flag. */
  | { kind: "proves"; flag: number; card: CardId }
  /** No unseen Troop card beats the player's finished side; they hold the cards that would. */
  | { kind: "safe"; flag: number; formation: string; held: CardId[]; tactics: number }
  /** The Flag can be claimed next turn; `card` is set if seeing it there is what makes it so. */
  | { kind: "prepares"; flag: number; cards: CardId[]; card?: CardId }
  | { kind: "beatable"; flag: number; formation: string; cards: CardId[]; chance: number }
  /** Chance that the opponent can claim next turn, here and after the other move. */
  | { kind: "exposed"; flag: number; chance: number; instead: number }
  | { kind: "weakens"; flag: number; best: string; was: string }
  | { kind: "reopens" | "gives_up"; flag: number }
  /** How often the player won the Flag when both moves were played on, here and after the other. */
  | { kind: "wins_flag"; flag: number; chance: number; instead: number };

export interface Option {
  steps: Omit<GameEvent, "by">[];
  loss: number;
  played: boolean;
  /** The strongest is compared with the move played, or the runner-up; all others with the strongest. */
  why: Why[];
}

/** How good one decision was, going by what its player could see. */
export interface Verdict {
  turn: number;
  event: number;
  by: Side;
  /** Chance of winning given away, 0 to 1. Exactly 0 when nothing clearly stronger was found. */
  loss: number;
  /** What would have been stronger. */
  better: Omit<GameEvent, "by">[];
  /** Every other option gave away a lot. */
  only: boolean;
  /** Of winning after the strongest option, going by what the player could see. */
  chance: number | null;
  /** The strongest first. Empty if there was no choice between actions. */
  options: Option[];
}

/** What one drawn card was worth to its player next to the average card, in chance of winning. */
export interface Draw {
  turn: number;
  event: number;
  by: Side;
  luck: number;
}

export interface Review {
  /** 1 once everything is worked out. */
  progress: number;
  /** My chance of winning in each frame of the replay, with both hands known. */
  chances: (number | null)[];
  moves: Verdict[];
  /** How much the opening hands favored me. */
  deal_luck: number | null;
  draws: Draw[];
}
