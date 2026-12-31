import type { ReactNode } from "react";
import { CardFace, cardName } from "../game/cards";
import { Bars, Columns, exact, Fact, plain, range, share } from "../game/charts";
import { Pennant } from "../game/Table";
import data from "../statistics.json";
import type { CardId } from "../protocol";
import { Page } from "./Page";

/** Written by `training/gather_statistics.py`. */
const { source } = data;

const find = <T extends { id: unknown }>(list: T[], id: T["id"]) => list.find((e) => e.id === id)!;

const FORMATION_CARDS: Record<string, CardId[]> = {
  Wedge: ["red-3", "red-4", "red-5"],
  Phalanx: ["yellow-8", "red-8", "green-8"],
  "Battalion Order": ["blue-2", "blue-4", "blue-7"],
  "Skirmish Line": ["yellow-4", "green-5", "red-6"],
  Host: ["yellow-5", "blue-5", "green-3"],
};
/** Distance from the middle Flag, as the Flags it stands for. */
const FLAGS = ["Flag 5", "Flags 4 and 6", "Flags 3 and 7", "Flags 2 and 8", "Flags 1 and 9"];
const STAGES = ["Turns 1 to 5", "Turns 6 to 10", "Turns 11 to 15", "Later"];
const SUPPORT: Record<string, ReactNode> = {
  neighbor: "Same color, next value",
  near: "Same color, one value between",
  same: "Same value",
  alone: "None",
};
const HANDS: Record<string, string> = {
  wedge: "A finished Wedge",
  three: "Three cards of the same value",
  high: "Highest fifth by total",
  low: "Lowest fifth by total",
};

const MOVE = "the average move with the same hand";

const DECIDED: Record<string, string> = {
  early: "Claimed before the other side was finished",
  kind: "By the better kind of formation",
  total: "By the higher total",
};
const ENDINGS: Record<string, string> = {
  three: "Three adjacent Flags",
  five: "Any five Flags",
  both: "Both at once",
};

function Art({ cards }: { cards: CardId[] }) {
  return (
    <span className="art" aria-hidden="true">
      {cards.map((c) => <span key={c} className="card"><CardFace card={c} /></span>)}
    </span>
  );
}
const count = (n: number) => n.toLocaleString("en-US");

export function Statistics() {
  const pairs = (data.tactics.length * (data.tactics.length - 1)) / 2;
  const drawn = (list: { n: number }[]) => count(list.reduce((sum, t) => sum + t.n, 0));
  const flags = [4, 3, 2, 1, 0, 1, 2, 3, 4].map((d, i) => ({ ...find(data.flags, d), flag: i + 1 }));
  const hasDrawn = data.decks.has_drawn_by_turn;
  const tie = find(data.decided, "tie");
  const [short, , long] = data.turns_spread;
  const inOrder = <T extends { id: number }>(list: T[]) => [...list].sort((a, b) => a.id - b.id);
  return (
    <Page title="Statistics">
      <p className="lead">What happened in {count(source.games)} games that General played against itself.</p>
      <p>
        They were played by an earlier version of General, which compared {source.candidates} moves
        for each decision. The General you play against today may choose differently.
      </p>
      <p>
        These are General's habits, not proof of the best way to play.
      </p>
      <p>
        A share, such as 38%, is how often something happens. A signed number, such as +2.5 points
        of winning chance, is what something does to winning: 52.5% of games instead of 50%. The
        range or ± after a number is its margin of error, and so is the thin line in a chart. Where
        two lines overlap, the difference may be chance.
      </p>

      <Section title="Tactics cards, best first">
        <p>
          Which card you draw is chance, so this compares how the games ended for whoever drew each
          card, leaving out what the position already promised before the draw.
        </p>
        <p>
          Few of these differences are clear: only {data.tactics_clear_pairs} of the {pairs} pairs of
          cards are further apart than chance explains. Cards with the same rank are too close to
          call.
        </p>
        <Bars
          name="What drawing each Tactics card does to winning"
          kind="effect"
          against="drawing an average Tactics card"
          rows={data.tactics.map((t) => ({
            ...t, label: cardName(t.id), art: <Art cards={[t.id]} />, note: <>Won {share(t.won.value)} of games <span>({range(t.won)})</span></>,
          }))}
        />
        <ul className="facts">
          <Fact estimate={data.leader_in_wedge}>of Leaders that finish a formation finish a Wedge.</Fact>
          <Fact estimate={find(data.cover_wins, "fog")}>of claimed Flags with Fog go to the player who laid it.</Fact>
          <Fact estimate={find(data.cover_wins, "mud")}>of claimed Flags with Mud go to the player who laid it.</Fact>
        </ul>
      </Section>

      <Section title="Troop or Tactics?">
        <p>
          {share(data.decks.took.value)} of General's draws are from the Tactics deck, most of them
          late. Turns are counted for each player separately.
        </p>
        <h3>Which deck it draws from</h3>
        <Columns
          title="Draws from the Tactics deck by turn"
          unit="Turn"
          kind="share"
          of="draws"
          that="that are from the Tactics deck, turn by turn"
          top={0.75}
          grid={[0.25, 0.5, 0.75]}
          columns={data.decks.took_by_turn.map((t) => ({
            ...t,
            tick: t.id === 20 ? "20+" : t.id % 5 === 0 || t.id === 1 ? t.id : "",
            name: t.id === 20 ? "20 or later" : `${t.id}`,
          }))}
        />
        <h3>Who has drawn a Tactics card by then</h3>
        <Columns
          title="Players who have drawn a Tactics card by each turn"
          unit="By turn"
          kind="share"
          of="players"
          that="who have drawn at least one Tactics card by the end of each turn"
          noteTitle="Tactics cards per player"
          top={1}
          grid={[0.25, 0.5, 0.75, 1]}
          columns={hasDrawn.map((t) => ({
            ...t,
            tick: t.id % 5 === 0 || t.id === 1 ? t.id : "",
            name: `${t.id}`,
            note: t.cards.toFixed(1),
          }))}
        />
        <p>
          All players count at every turn. When a game ends, both stay at what they had drawn by then.
          Cards drawn with Scout count too.
        </p>
        <h3>What drawing a Tactics card does to winning</h3>
        <p>
          This probably undervalues Tactics cards. General chooses its deck, so results can't compare
          the two fairly. These numbers come from its network playing on without looking ahead, and
          then it misses good moves with cards like Redeploy and Traitor.
        </p>
        <Bars
          name="What an average Tactics card does to winning, by turn"
          kind="effect"
          against="drawing an average Troop card"
          rows={data.decks.gap_by_stage.map((g) => ({ ...g, label: STAGES[g.id] }))}
        />
      </Section>

      <Section title="Formations">
        <h3>How often each formation wins its Flag</h3>
        <Bars
          name="How often each formation wins its Flag"
          kind="share"
          of="claimed Flags"
          that="with this formation on them, won by its player"
          rows={data.formations.map((f) => ({
            ...f.wins, label: f.id, art: <Art cards={FORMATION_CARDS[f.id]} />, note: `${share(f.made.value)} of finished formations`,
          }))}
        />
        <h3>Wedges by their highest card</h3>
        <Columns
          title="Wedges by their highest card" unit="Highest card" labels top={1}
          kind="share" of="claimed Flags" that="with this Wedge on them, won by its player"
          columns={data.wedges.map((w) => ({ ...w, tick: w.id, name: `${w.id}` }))}
        />
        <h3>Phalanxes by value</h3>
        <Columns
          title="Phalanxes by value" unit="Value" labels top={1}
          kind="share" of="claimed Flags" that="with this Phalanx on them, won by its player"
          columns={data.phalanxes.map((w) => ({ ...w, tick: w.id, name: `${w.id}` }))}
        />
        <h3>How Flags are decided</h3>
        <Bars name="How Flags are decided" kind="share" of="claimed Flags" that="decided this way" rows={data.decided.filter((d) => d !== tie).map((d) => ({ ...d, label: DECIDED[d.id] }))} />
        <p>Equal totals decided {Math.round(tie.value * tie.n)} of {count(tie.n)} Flags.</p>
      </Section>

      <Section title="Troop cards">
        <p>What drawing each value does to winning. This is measured by results, like the Tactics cards.</p>
        <Columns
          title="What drawing each value does to winning" unit="Value" labels
          kind="effect" against="drawing an average Troop card"
          columns={inOrder(data.troops).map((t) => ({ ...t, tick: t.id, name: `${t.id}` }))}
        />
      </Section>

      <Section title="Flags">
        <h3>What claiming the first Flag does to winning</h3>
        <p>This is from quick games, in which General didn't look ahead.</p>
        <Columns
          title="What claiming the first Flag does to winning" unit="Flag" labels
          kind="effect" against="your opponent claiming that Flag"
          columns={flags.map((f) => ({ ...f, tick: <Pennant number={f.flag} />, name: `${f.flag}` }))}
        />
        <h3>Where General plays its first three Troop cards</h3>
        <Bars name="Where the first three Troop cards go" kind="share" of="these cards" that="played at each Flag" rows={data.early_flags.map((f) => ({ ...f, label: FLAGS[f.id] }))} />
      </Section>

      <Section title="The first move">
        <p>
          What each first move does to winning, from all first moves with {count(source.openings)}{" "}
          opening hands, played out to the end. General didn't look ahead in these games either, and it
          played too few full games to check differences this small.
        </p>
        <h3>By Flag</h3>
        <Bars name="First move by Flag" kind="effect" against={MOVE} rows={data.opening.flag.map((r) => ({ ...r, label: FLAGS[r.id] }))} />
        <h3>By the best partner in your hand</h3>
        <Bars name="First move by partner" kind="effect" against={MOVE} rows={data.opening.support.map((r) => ({ ...r, label: SUPPORT[r.id] }))} />
        <h3>By value</h3>
        <Columns
          title="First move by value" unit="Value" labels
          kind="effect" against={MOVE}
          columns={inOrder(data.opening.value).map((v) => ({ ...v, tick: v.id, name: `${v.id}` }))}
        />
      </Section>

      <Section title="Opening hands">
        <p>
          What a hand does to winning. General's network judged the hands without playing them.
        </p>
        <Bars
          name="What opening hands do to winning"
          kind="effect"
          against="an average hand"
          rows={data.hands.marks.map((m) => ({ ...m, label: HANDS[m.id], note: `${share(m.share)} of hands` }))}
        />
        <p>
          The best tenth of hands win {share(data.hands.best_tenth.value)} of games, and the worst
          tenth {share(data.hands.worst_tenth.value)}.
        </p>
      </Section>

      <Section title="How games go">
        <ul className="facts">
          <Fact estimate={data.first_player} format={exact}>
            of games are won by whoever goes first. This is from {count(source.deals)} quick games, in
            which General didn't look ahead.
          </Fact>
          <Fact estimate={data.turns} format={plain}>turns in a game, counting both players. Eight in ten games take {short} to {long}.</Fact>
          <Fact estimate={data.luck.luckier_won}>of games are won by the player who had the better cards.</Fact>
        </ul>
        <h3>How games are won</h3>
        <Bars name="How games are won" kind="share" of="games" that="won this way" rows={data.ending.map((r) => ({ ...r, label: ENDINGS[r.id] }))} />
        <h3>Coming back</h3>
        <ul className="facts">
          <Fact estimate={data.first_claim_wins}>of games are won by whoever claims the first Flag.</Fact>
          {data.behind_wins.map((b) => (
            <Fact key={b.id} estimate={b}>of players who fall {["one Flag", "two Flags", "three Flags"][b.id - 1]} behind still win.</Fact>
          ))}
          <Fact estimate={find(data.comeback, 25)}>of winners had a winning chance below 25% at some point.</Fact>
          <Fact estimate={find(data.comeback, 10)}>of winners had a winning chance below 10% at some point.</Fact>
        </ul>
        <h3>How often the favorite wins</h3>
        <Bars name="How often the favorite wins" kind="share" of="games" that="won by the player with the better winning chance at that point" rows={data.favorite_wins.map((r) => ({ ...r, label: `After ${r.id} turns each` }))} />
      </Section>

      <Section title="How these were measured">
        <p>
          Cards are compared by {drawn(data.tactics)} draws from the Tactics deck and{" "}
          {drawn(data.troops)} from the Troop deck. How often a card's player wins after playing it
          would mislead, since players who are losing play different cards. To leave less to chance,
          the winning chance before the draw and the luck of later draws are taken off each result.
        </p>
        <p>
          Where results can't answer, General's network did: Troop or Tactics, Flags, first
          moves, opening hands and going first. Without looking ahead it plays worse than
          General, so trust those numbers less.
        </p>
        <p>
          The true number is within the margin of error 19 times out of 20. That covers chance only:
          another player may get more, or less, out of a card than General does.
        </p>
      </Section>
    </Page>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return <section className="statistic"><h2>{title}</h2>{children}</section>;
}
