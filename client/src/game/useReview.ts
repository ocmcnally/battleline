import { useEffect, useState } from "react";
import { useApi } from "../lib/api";
import type { Review } from "../protocol";

const ASK_AGAIN_MS = 700;
/** After an error. The server may only be restarting, or the connection may have dropped. */
const RETRY_MS = 3000;

/** The analysis of a finished game, filling in while the server works on it. What has arrived stays. */
export function useReview(roomId: string): { review: Review | null; error: string | null } {
  const api = useApi();
  const [review, setReview] = useState<Review | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let timer = 0;
    let stopped = false;
    const ask = () =>
      api<Review>("GET", `/api/rooms/${roomId}/review`).then(
        (now) => {
          if (stopped) return;
          setReview(now);
          setError(null);
          if (now.progress < 1) timer = window.setTimeout(ask, ASK_AGAIN_MS);
        },
        (e: Error) => {
          if (stopped) return;
          setError(e.message);
          timer = window.setTimeout(ask, RETRY_MS);
        },
      );
    ask();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [api, roomId]);
  return { review, error };
}
