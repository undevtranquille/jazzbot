import tailwindcss from '@tailwindcss/vite'
import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vitest/config'
import pkg from './package.json'

export default defineConfig({
  // Tailwind v4 is CSS-first: no config file, the entry is src/style.css.
  plugins: [vue(), tailwindcss()],
  // The version shown in the footer: package.json's, the monorepo's single version.
  define: { __APP_VERSION__: JSON.stringify(pkg.version) },
  server: {
    // Explicit IPv4, like uvicorn: the address VS Code's port tunnel follows.
    host: '127.0.0.1',
    // 5173, Vite's default, is the port the dev container forwards: fail rather than move.
    strictPort: true,
    // The API runs in the same container (`make run`). Same origin for the browser,
    // so the API needs no CORS.
    proxy: { '/v1': process.env.API_PROXY_TARGET || 'http://127.0.0.1:8000' },
  },
  test: {
    // happy-dom over jsdom: fewer dependencies.
    environment: 'happy-dom',
  },
})
