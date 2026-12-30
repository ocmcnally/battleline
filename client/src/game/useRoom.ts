import { useCallback, useEffect, useRef, useState } from "react";
import { socketUrl } from "../lib/api";
import { useSession } from "../lib/session";
import type { RoomState, ServerMessage } from "../protocol";

const PING_EVERY = 25_000;

/** The live state of one room. Reconnects on its own until the server says the room is gone. */
export function useRoom(roomId: string) {
  const { getToken, name } = useSession();
  const nameNow = useRef(name);
  nameNow.current = name;
  const [room, setRoom] = useState<RoomState | null>(null);
  const [connected, setConnected] = useState(false);
  const [gone, setGone] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const socket = useRef<WebSocket | null>(null);

  useEffect(() => {
    let closed = false;
    let attempt = 0;
    let timer = 0;

    async function connect() {
      const token = await getToken();
      if (closed) return;
      const ws = new WebSocket(socketUrl(`/ws/${roomId}`));
      socket.current = ws;
      ws.onopen = () => ws.send(JSON.stringify({ type: "hello", token, name: nameNow.current }));
      ws.onmessage = (event) => {
        const message = JSON.parse(event.data as string) as ServerMessage;
        if (message.type === "state") {
          attempt = 0;
          setConnected(true);
          setError(null);
          setRoom(message);
        } else if (message.type === "error") {
          setError(message.message);
        } else if (message.type === "gone") {
          closed = true;
          setGone(message.message);
        }
      };
      ws.onclose = () => {
        setConnected(false);
        if (!closed) timer = window.setTimeout(connect, Math.min(8000, 400 * 2 ** attempt++));
      };
    }

    setRoom(null);
    setGone(null);
    void connect();
    const ping = window.setInterval(() => {
      if (socket.current?.readyState === WebSocket.OPEN) socket.current.send('{"type":"ping"}');
    }, PING_EVERY);
    return () => {
      closed = true;
      clearTimeout(timer);
      clearInterval(ping);
      socket.current?.close();
    };
  }, [roomId, getToken]);

  const send = useCallback((message: object) => {
    setError(null);
    if (socket.current?.readyState === WebSocket.OPEN) {
      socket.current.send(JSON.stringify(message));
    }
  }, []);

  return { room, connected, gone, error, send };
}
