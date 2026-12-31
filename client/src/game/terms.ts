import type { Terms } from "../protocol";

export function describeClock(terms: Terms): string {
  if (!terms.time_ms) return "No clock";
  const minutes = terms.time_ms / 60_000;
  const extra = terms.increment_ms ? ` + ${terms.increment_ms / 1000}s` : "";
  return `${minutes} min${extra}`;
}

export function describeTerms(terms: Terms): string {
  const parts = [describeClock(terms), terms.rated ? "rated" : "unrated"];
  if (terms.advanced) parts.push("Advanced Rule");
  return parts.join(", ");
}
