import type { Side, View } from "../protocol";

/** Flags won and Tactics played in one position. */
export function Score({ view, side }: { view: View; side: Side }) {
  const flags = view.flags.filter((f) => f.claimed === side).length;
  return (
    <>
      {flags} {flags === 1 ? "Flag" : "Flags"}, {view.tactics_played[side]} Tactics
      <span className="wide-only"> played</span>
    </>
  );
}
