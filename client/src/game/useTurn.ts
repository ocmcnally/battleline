import { useEffect, useMemo, useState } from "react";
import type { Action, CardId, Deck, View } from "../protocol";
import { cardName, parseTroop, TACTICS } from "./cards";

const GUILE = ["scout", "redeploy", "deserter", "traitor"] as const;
type Guile = (typeof GUILE)[number];
const isGuile = (card: CardId): card is Guile => (GUILE as readonly string[]).includes(card);

export interface Target {
  flag: number;
  card: CardId;
}

/**
 * Turns the server's list of legal actions into things on the table the player can touch, and
 * remembers the half-finished choice (a selected card, or a chosen target) between clicks.
 */
export function useTurn(view: View, act: (id: number) => void) {
  const [selected, setSelected] = useState<CardId | null>(null);
  const [target, setTarget] = useState<Action | null>(null);
  /** Drawing ends the turn, so the first try with a Flag still to claim only gives a warning. */
  const [warned, setWarned] = useState(false);

  const over = view.phase === "over";
  const legalKey = view.legal.map((a) => a.id).join();
  useEffect(() => {
    setSelected(null);
    setTarget(null);
    setWarned(false);
  }, [legalKey, over]);

  return useMemo(() => {
    const { legal, phase } = view;
    const only = (kind: Action["kind"]) => legal.filter((a) => a.kind === kind);

    const canUse = new Set<CardId>();
    for (const a of legal) {
      if (a.kind === "play" || a.kind === "return") canUse.add(a.card!);
      else if ((GUILE as readonly string[]).includes(a.kind)) canUse.add(a.kind);
    }

    const flags = new Map<number, Action>();
    const placing = only("place");
    for (const a of placing) flags.set(a.flag!, a);
    if (selected) for (const a of only("play")) if (a.card === selected) flags.set(a.flag!, a);

    const targets =
      selected && isGuile(selected) && selected !== "scout" ? only(selected) : [];
    const findTarget = (t: Target) =>
      targets.find((a) => a.flag === t.flag && a.target === t.card);

    const claims = new Map(only("claim").map((a) => [a.flag!, a]));
    const decks = new Map<Deck, Action>(only("draw").map((a) => [a.deck!, a]));

    function pick(card: CardId) {
      if (phase === "scout_return") {
        act(only("return").find((a) => a.card === card)!.id);
        return;
      }
      setTarget(null);
      setSelected((now) => (now === card ? null : card));
    }

    return {
      selected,
      /** The card that would go down on a Flag: the one lifted off the table, or the selected one. */
      placing: view.held ?? selected,
      target,
      canUse,
      flags,
      claims,
      decks,
      pick,
      /** Select without toggling, for the start of a drag. */
      lift: (card: CardId) => {
        setTarget(null);
        setSelected(card);
      },
      clear: () => {
        setSelected(null);
        setTarget(null);
      },
      dropOn: (flag: number) => {
        const action = flags.get(flag);
        if (action) act(action.id);
      },
      claim: (flag: number) => act(claims.get(flag)!.id),
      draw: (deck: Deck) => {
        if (claims.size && !warned) setWarned(true);
        else act(decks.get(deck)!.id);
      },
      canTarget: (t: Target) => Boolean(findTarget(t)),
      isTarget: (t: Target) => target?.flag === t.flag && target.target === t.card,
      aim: (t: Target) => setTarget(findTarget(t) ?? null),
      buttons: buttons(),
      prompt: prompt(),
    };

    function buttons(): { label: string; run: () => void; quiet?: boolean }[] {
      const out: { label: string; run: () => void; quiet?: boolean }[] = [];
      if (selected === "scout" && legal.some((a) => a.kind === "scout")) {
        out.push({ label: "Send the Scout", run: () => act(only("scout")[0].id) });
      }
      if (target) {
        const verb = { redeploy: "Move", deserter: "Discard", traitor: "Take" }[target.kind as string];
        out.push({ label: `${verb} ${cardName(target.target!)}`, run: () => act(target.id) });
      }
      if (phase === "draw") {
        for (const [flag, a] of claims) out.push({ label: `Claim Flag ${flag + 1}`, run: () => act(a.id) });
      }
      for (const a of only("discard")) {
        out.push({ label: "Discard it", run: () => act(a.id), quiet: true });
      }
      for (const a of only("pass")) out.push({ label: "Pass", run: () => act(a.id), quiet: true });
      for (const a of only("end")) out.push({ label: "End turn", run: () => act(a.id) });
      return out;
    }

    function prompt(): string {
      // Tactics cards can be read at any time, not just played.
      if (view.turn !== "me") return selected && !parseTroop(selected) ? explain(selected) : "";
      const held = view.held && cardName(view.held);
      switch (phase) {
        case "redeploy_to":
          return `Choose a Flag for ${held}, or discard it.`;
        case "traitor_to":
          return `Choose a Flag for ${held}. It fights for you now.`;
        case "scout_draw":
          return `Draw from either deck. ${view.scout_left} to go.`;
        case "scout_return":
          return `Put ${view.scout_left === 2 ? "two cards" : "one more card"} back on top of ${
            view.scout_left === 2 ? "their decks" : "its deck"
          }.`;
        case "draw":
          if (decks.size === 0) return `Claim ${claimList()}, or end your turn.`;
          if (claims.size === 0) return "Draw a card to end your turn.";
          return warned
            ? `Drawing ends your turn, and you can still claim ${claimList()}. Draw again to leave it.`
            : `You can claim ${claimList()} before you draw.`;
      }
      if (!selected) {
        const passing = legal.some((a) => a.kind === "pass");
        const play = passing ? "pass, as you have no Troop card you can play" : "play a card";
        return claims.size ? `Your turn. Claim ${claimList()}, or ${play}.` : `Your turn. ${play[0].toUpperCase()}${play.slice(1)}.`;
      }
      if (!canUse.has(selected)) return whyNot(selected);
      if (selected === "scout") return explain(selected);
      if (isGuile(selected)) return target ? "" : explain(selected);
      return parseTroop(selected) ? `Choose a Flag for ${cardName(selected)}.` : explain(selected);
    }

    function claimList(): string {
      const flags = [...claims.keys()].map((f) => f + 1);
      if (flags.length === 1) return `Flag ${flags[0]}`;
      return `Flag ${flags.slice(0, -1).join(", ")} or ${flags.at(-1)}`;
    }

    function whyNot(card: CardId): string {
      const open = view.flags.filter((f) => !f.claimed);
      const full = open.every((f) => f.mine.cards.length >= f.needs);
      if (parseTroop(card)) return "Your side of every unclaimed Flag is full.";
      if (view.tactics_played.me > view.tactics_played.opp) {
        return "You are one Tactics card ahead. Your opponent has to play one first.";
      }
      switch (card) {
        case "scout":
          return "There are fewer than three cards left to draw.";
        case "redeploy":
          return "You have no card at an unclaimed Flag to move.";
        case "deserter":
          return "Your opponent has no card at an unclaimed Flag.";
        case "traitor":
          return full
            ? "Traitor needs an empty slot for the card it takes, and your side of every unclaimed Flag is full."
            : "Your opponent has no Troop card at an unclaimed Flag.";
      }
      if (full) return "Your side of every unclaimed Flag is full.";
      // Only a second Leader can't be played while there is room.
      return "You have already played a Leader, and may only ever have one.";
    }
  }, [view, act, selected, target, warned]);
}

const explain = (card: CardId) => `${TACTICS[card].name}: ${TACTICS[card].text}`;

export type Turn = ReturnType<typeof useTurn>;
