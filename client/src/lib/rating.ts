import type { Rating } from "../protocol";

/** `1512`, `1512?` after only a few games, or `1590 ± 200` for a bot. */
export function showRating({ rating, provisional, margin }: Rating): string {
  if (margin) return `${rating} ± ${margin}`;
  return `${rating}${provisional ? "?" : ""}`;
}
