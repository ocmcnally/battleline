import { useEffect, useState } from "react";
import { useApi } from "../lib/api";
import type { Review } from "../protocol";

const ASK_AGAIN_MS = 700;

/** The analysis of a finished game, filling in while the server works on it. */
export function useReview(roomId: string): { review: Review | null; failed: boolean } {
  const api = useApi();
  const [review, setReview] = useState<Review | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let timer = 0;
    let stopped = false;
    const ask = () =>
      api<Review>("GET", `/api/rooms/${roomId}/review`).then(
        (now) => {
          if (stopped) return;
          setReview(now);
          if (now.progress < 1) timer = window.setTimeout(ask, ASK_AGAIN_MS);
        },
        () => !stopped && setFailed(true),
      );
    ask();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [api, roomId]);
  return { review, failed };
}
