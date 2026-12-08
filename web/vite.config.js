import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

// Pure single-file frontend build; runtime JSON is served directly by FastAPI from artifacts/.
export default defineConfig({
  base: "./",
  plugins: [react(), viteSingleFile()],
  server: {
    proxy: {
      "/api": "http://localhost:8000",
      "/pulse.json": "http://localhost:8000",
      "/dts_model.json": "http://localhost:8000",
    },
  },
});
