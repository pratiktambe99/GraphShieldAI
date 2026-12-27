import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

// Dev-server proxy: the dashboard talks to the API same-origin in dev,
// so the browser never needs CORS. Override the target with VITE_PROXY_TARGET.
const API_TARGET = process.env.VITE_PROXY_TARGET ?? "http://127.0.0.1:8000";

const API_PREFIXES = ["/health", "/transactions", "/alerts", "/models", "/metrics"];

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: Object.fromEntries(
      API_PREFIXES.map((prefix) => [prefix, { target: API_TARGET, changeOrigin: true }]),
    ),
  },
});