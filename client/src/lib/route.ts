import { useSyncExternalStore } from "react";

/** Hash routes: `#/`, `#/game/ID`, `#/join/ID`, `#/replay/ID`, `#/rules`, `#/statistics`, `#/ranking`, `#/profile`. */
export function useRoute(): string[] {
  const hash = useSyncExternalStore(
    (notify) => {
      addEventListener("hashchange", notify);
      return () => removeEventListener("hashchange", notify);
    },
    () => location.hash,
  );
  return hash.replace(/^#\/?/, "").split("/").filter(Boolean);
}

export function go(path: string): void {
  location.hash = path;
}
