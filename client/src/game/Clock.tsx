import { useEffect, useState } from "react";

/** Counts down from the server's last figure while `running`. */
export function Clock({ ms, running }: { ms: number; running: boolean }) {
  const [left, setLeft] = useState(ms);
  useEffect(() => {
    setLeft(ms);
    if (!running) return;
    const start = performance.now();
    const timer = setInterval(() => setLeft(Math.max(0, ms - (performance.now() - start))), 100);
    return () => clearInterval(timer);
  }, [ms, running]);
  const seconds = Math.ceil(left / 1000);
  const text =
    left < 10_000
      ? (left / 1000).toFixed(1)
      : `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  return (
    <span role="timer" className={`clock ${running ? "running" : ""} ${left < 20_000 ? "low" : ""}`}>{text}</span>
  );
}
