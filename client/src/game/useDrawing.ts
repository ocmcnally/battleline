import { useLayoutEffect, useRef, type RefObject } from "react";
import type { CardId } from "../protocol";
import { parseTroop } from "./cards";

const FLIGHT_MS = 650;

/** Shows each card I draw on its way from the deck to its place in my hand. */
export function useDrawing(root: RefObject<HTMLElement>, drawn: Set<CardId | undefined>) {
  const before = useRef(drawn);
  useLayoutEffect(() => {
    const arrived = [...drawn].filter((card) => card && !before.current.has(card)) as CardId[];
    before.current = drawn;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    for (const card of arrived) {
      const place = root.current?.querySelector<HTMLElement>(`.hand [data-card="${card}"]`);
      const deck = root.current?.querySelector(`.deck.${parseTroop(card) ? "troops" : "tactics"}`);
      if (!place || !deck) continue; // looking back at an earlier turn
      const [from, to] = [deck.getBoundingClientRect(), place.getBoundingClientRect()];
      const x = from.x + from.width / 2 - (to.x + to.width / 2);
      const y = from.y + from.height / 2 - (to.y + to.height / 2);
      const size = Math.min(1, from.height / to.height);
      place.animate(
        [{ transform: `translate(${x}px, ${y}px) scale(${size})`, zIndex: 5 }, { transform: "none", zIndex: 5 }],
        { duration: FLIGHT_MS, easing: "cubic-bezier(0.3, 0, 0.2, 1)" },
      );
    }
  }, [root, drawn]);
}
