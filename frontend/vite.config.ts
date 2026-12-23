import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api/qa': {
        target: 'http://localhost:8000',
        rewrite: (path) => path.replace(/^\/api\/qa/, ''),
      },
      '/api/ingestion': {
        target: 'http://localhost:8001',
        rewrite: (path) => path.replace(/^\/api\/ingestion/, ''),
      },
    },
  },
})