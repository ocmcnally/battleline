import { useCallback, useRef } from "react";
import { useSession } from "./session";

const BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? "";

export function socketUrl(path: string): string {
  const url = new URL(BASE + path, location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.href;
}

/** A `fetch` that identifies the player and turns failures into readable errors. */
export function useApi() {
  const { getToken, name } = useSession();
  const nameNow = useRef(name); // typing a name must not re-run everything that uses the API
  nameNow.current = name;
  return useCallback(
    async <T,>(method: string, path: string, body?: object): Promise<T> => {
      const reply = await fetch(BASE + path, {
        method,
        headers: {
          Authorization: `Bearer ${await getToken()}`,
          // Header values must be ASCII. The full name follows in the WebSocket greeting.
          "X-Guest-Name": nameNow.current.replace(/[^\x20-\x7e]/g, ""),
          ...(body ? { "Content-Type": "application/json" } : {}),
        },
        body: body && JSON.stringify(body),
      }).catch(() => {
        throw new Error("Can't reach the server. Check your connection and try again.");
      });
      const data = await reply.json().catch(() => null);
      if (!reply.ok) {
        const detail = data?.detail;
        throw new Error(typeof detail === "string" ? detail : "Something went wrong. Try again.");
      }
      return data as T;
    },
    [getToken],
  );
}
