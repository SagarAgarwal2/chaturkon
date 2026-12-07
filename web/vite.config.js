import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

// Single-file build: JS + CSS are inlined into dist/index.html; the two data
// files stay beside it and are fetched at runtime (FastAPI serves dist/ as-is).
export default defineConfig({
  base: "./",
  plugins: [react(), viteSingleFile()],
  server: { proxy: { "/api": "http://localhost:8000" } },
});
