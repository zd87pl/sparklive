import { defineConfig, defaultClientConditions } from "vite";

const COOP_COEP_HEADERS = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "credentialless",
};

export default defineConfig({
  resolve: {
    // Keep onnxruntime-web WASM binaries external so dist/ stays under Cloudflare Workers' 25 MiB asset limit.
    conditions: ["onnxruntime-web-use-extern-wasm", ...defaultClientConditions],
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  worker: {
    format: "es",
  },
  server: {
    host: "0.0.0.0",
    port: 5173,
    headers: COOP_COEP_HEADERS,
  },
  preview: {
    host: "0.0.0.0",
    port: 4173,
    headers: COOP_COEP_HEADERS,
  },
  build: {
    target: "es2022",
    sourcemap: false,
    chunkSizeWarningLimit: 3000,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ["three"],
          onnx: ["onnxruntime-web"],
        },
      },
    },
  },
});
