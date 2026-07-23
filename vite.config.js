import { defineConfig } from 'vite';

// The @mujoco/mujoco emscripten glue must not be pre-bundled/transformed by esbuild,
// and its .wasm is pulled in via `?url`. base:'./' keeps asset paths relative so the
// static build works on Vercel / GitHub Pages / any subpath.
export default defineConfig({
  base: './',
  optimizeDeps: { exclude: ['@mujoco/mujoco'] },
  server: { fs: { allow: ['..'] } },
  build: { target: 'esnext', chunkSizeWarningLimit: 20000 },
});
