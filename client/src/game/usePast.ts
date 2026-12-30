import { useCallback, useEffect, useState } from "react";
import { useApi } from "../lib/api";
import type { ActiveRoom, Past, View } from "../protocol";

/**
 * Looking back through the turns of the game being played. `at` is how many turns had been played
 * in the position on show, or null for the live table. Anything that happens in the game returns
 * to the live table by itself, because a choice only holds for the moment it was made in.
 */
export function usePast(room: ActiveRoom, turns: number) {
  const api = useApi();
  const moment = `${room.game_number}:${room.events.length}`;
  const [choice, setChoice] = useState<{ moment: string; at: number } | null>(null);
  const [past, setPast] = useState<Past | null>(null);
  const at = choice?.moment === moment && choice.at < turns ? choice.at : null;
  const view: View | undefined =
    at !== null && past?.game_number === room.game_number ? past.frames[at] : undefined;

  // Positions fetched during the game lack the opponent's hands, which are open once it is over.
  const missing = at !== null && (!view || (room.status === "over" && !view.opp_cards));
  useEffect(() => {
    if (!missing) return;
    let stale = false;
    api<Past>("GET", `/api/rooms/${room.room}/history`).then(
      (loaded) => !stale && setPast(loaded),
      () => !stale && setChoice(null),
    );
    return () => {
      stale = true;
    };
  }, [api, missing, moment, room.room]);

  const show = useCallback((turn: number) => setChoice({ moment, at: Math.max(0, turn) }), [moment]);
  const now = at ?? turns;
  const step = useCallback((by: number) => show(now + by), [show, now]);
  const live = useCallback(() => setChoice(null), []);
  return { at, view, now, show, step, live };
}

export type PastControls = ReturnType<typeof usePast>;
