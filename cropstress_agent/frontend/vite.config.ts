import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';

// This file runs in Node, but the frontend tsconfig ships no Node types.
const nodeEnv = (globalThis as unknown as { process?: { env?: Record<string, string | undefined> } })
  .process?.env;
// run_all.sh exports API_PORT when the API is launched on another port.
const apiPort = nodeEnv?.API_PORT || '8000';

export default defineConfig({
  plugins: [sveltekit()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    strictPort: false,
    allowedHosts: true,
    proxy: {
      '/api': {
        target: `http://127.0.0.1:${apiPort}`,
        changeOrigin: true
      }
    }
  }
});
