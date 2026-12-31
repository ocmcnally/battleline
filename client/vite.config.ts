import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const server = process.env.BATTLELINE_SERVER ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: Number(process.env.PORT ?? 5173),
    proxy: { "/api": server, "/ws": { target: server.replace("http", "ws"), ws: true } },
  },
});
