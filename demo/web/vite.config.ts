import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` proxies /data to demo/serve.py, which serves the exported JSON.
export default defineConfig({
  plugins: [react()],
  base: "./",
  build: { outDir: "dist", assetsInlineLimit: 0, chunkSizeWarningLimit: 800 },
  server: { proxy: { "/data": "http://127.0.0.1:8765" } },
});
