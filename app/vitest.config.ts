import { defineConfig } from 'vitest/config'

// Isolated from electron.vite.config.ts so unit tests run in a plain node env.
export default defineConfig({
  test: {
    include: ['src/**/*.test.ts'],
    environment: 'node'
  }
})
