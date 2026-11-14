import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// /api calls are forwarded to the Python server (uvicorn on port 8000).
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://localhost:8000" } },
});
