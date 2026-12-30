import { useEffect, useRef, type RefObject } from "react";

const USABLE = "button:not(:disabled), a[href], summary, input";
const ARROWS: Record<string, [number, number]> = {
  ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
};

/**
 * Play without a pointer. Arrow keys move to the nearest thing you can use in that direction, and
 * when an action removes the focused button, focus goes to `next`, the natural next choice.
 */
export function useKeys(root: RefObject<HTMLElement>, moment: string, next: string, clear: () => void) {
  const keyboard = useRef(false);

  useEffect(() => {
    const onPointer = () => (keyboard.current = false);
    const onKey = (e: KeyboardEvent) => {
      keyboard.current = true;
      if (document.querySelector("dialog[open]")) return;
      if (e.key === "Escape") return clear();
      const step = ARROWS[e.key];
      if (!step || !root.current || e.altKey || e.ctrlKey || e.metaKey) return;
      const from = document.activeElement;
      const start = from && from !== document.body && root.current.contains(from) ? from : null;
      const target = start
        ? nearest(root.current, start, step)
        : root.current.querySelector<HTMLElement>(next);
      if (!target) return;
      e.preventDefault();
      target.focus();
    };
    addEventListener("keydown", onKey);
    addEventListener("pointerdown", onPointer);
    return () => {
      removeEventListener("keydown", onKey);
      removeEventListener("pointerdown", onPointer);
    };
  }, [root, next, clear]);

  useEffect(() => {
    const lost = document.activeElement === document.body || document.activeElement?.matches(":disabled");
    if (keyboard.current && lost && !document.querySelector("dialog[open]")) {
      root.current?.querySelector<HTMLElement>(next)?.focus();
    }
  }, [root, moment, next]);
}

function nearest(root: HTMLElement, from: Element, [dx, dy]: [number, number]): HTMLElement | null {
  const center = (el: Element) => {
    const r = el.getBoundingClientRect();
    return { x: r.left + r.width / 2, y: r.top + r.height / 2, shown: r.width > 0 };
  };
  const a = center(from);
  let best: HTMLElement | null = null;
  let least = Infinity;
  for (const el of root.querySelectorAll<HTMLElement>(USABLE)) {
    const b = center(el);
    if (el === from || !b.shown) continue;
    const ahead = (b.x - a.x) * dx + (b.y - a.y) * dy;
    const aside = Math.abs(dx ? b.y - a.y : b.x - a.x);
    // Sideways stays in the row; up and down goes to the next row, then to the closest in it.
    const cost = dx ? ahead + aside * 6 : ahead * 3 + aside;
    if (ahead > 8 && (!dx || aside < 60) && cost < least) {
      least = cost;
      best = el;
    }
  }
  return best;
}
