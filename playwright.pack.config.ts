import { defineConfig } from '@playwright/test';

// apps/viewer/e2e/pack-install.spec.ts: a video dropped where the "3D from video" pack is not installed. Its own API (port
// 17702, the vault and packs folder of DAYCUBE_E2E_PACK) as the desktop app runs it, with a stand-in for the app and for
// the pack (scripts/start-api-test.mjs, apps/viewer/e2e/fixtures/pack/standin.py), and its own viewer (port 13001).
export default defineConfig({
  testDir: './apps/viewer/e2e',
  testMatch: 'pack-install.spec.ts',
  outputDir: './test-results/pack',
  timeout: 120000,
  workers: 1,
  use: { baseURL: 'http://127.0.0.1:13001', headless: true,
    viewport: { width: 1600, height: 1000 }, trace: 'off', screenshot: 'off' },
  webServer: [
    { command: 'node scripts/start-api-test.mjs', url: 'http://127.0.0.1:17702/health',
      reuseExistingServer: false, timeout: 60000,
      env: { DAYCUBE_E2E_PORT: '17702', DAYCUBE_E2E_PACK: '.daycube-e2e-pack' } },
    { command: 'npm run dev --workspace @daycube/viewer -- --port 13001', url: 'http://127.0.0.1:13001',
      reuseExistingServer: false, timeout: 60000,
      env: { DAYCUBE_API_TARGET: 'http://127.0.0.1:17702' } },
  ],
});
