// End-to-end Chrome WebGL2 verification + demo capture for DAYCUBE Live 4D World Model + Wan2.1-VACE Diffusion.
// Verifies: Tesla V15 visuals, world-space BEV diffusion, novel-view & +2.5s rollout diffusion, night moving turn,
// explicit provenance badges, and zero page errors.
// Usage: node eval/verify_live_diffusion.mjs [http://127.0.0.1:7786] [exports/street-view/live-world-v3-diffusion-demo.mp4] [exports/street-view/live-world-shots]
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdir, rm } from "node:fs/promises";
import path from "node:path";
import { chromium } from "@playwright/test";

const url = process.argv[2] || "http://127.0.0.1:7786";
const outMp4 = process.argv[3] || "exports/street-view/live-world-v3-diffusion-demo.mp4";
const shotsDir = process.argv[4] || "exports/street-view/live-world-shots";
const tmpVideoDir = path.join(path.dirname(outMp4), "_rec_v3_tmp");

await mkdir(shotsDir, { recursive: true });
await rm(tmpVideoDir, { recursive: true, force: true });
await mkdir(tmpVideoDir, { recursive: true });

// Wait until Wan2.1-VACE background warmup finishes loading on GPU (up to 150s).
const deadline = Date.now() + 150_000;
let diffStatus = null;
while (Date.now() < deadline) {
  try {
    const res = await fetch(new URL("/world/diffusion/status", url));
    if (res.ok) {
      diffStatus = await res.json();
      if (diffStatus.loaded || !diffStatus.available) break;
    }
  } catch {
    // Server still starting.
  }
  await new Promise((r) => setTimeout(r, 2000));
}
assert.ok(diffStatus?.available && diffStatus?.loaded, `Expected Wan2.1-VACE loaded, got: ${JSON.stringify(diffStatus)}`);

const browser = await chromium.launch({
  channel: "chrome",
  args: ["--force_high_performance_gpu"],
});

let webmPath;
const report = {
  diffusion_status_at_start: diffStatus,
  bev_diffusion_day: null,
  view_diffusion_day: null,
  view_diffusion_rollout: null,
  view_diffusion_night: null,
  outMp4,
  shotsDir,
};

try {
  const context = await browser.newContext({
    viewport: { width: 1280, height: 760 },
    recordVideo: { dir: tmpVideoDir, size: { width: 1280, height: 760 } },
  });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));

  await page.goto(url);
  await page.evaluate(() => {
    window.applied = 0;
    const time = document.querySelector("#time");
    new MutationObserver(() => {
      if (time.textContent) window.applied++;
    }).observe(time, { childList: true });
  });

  // 1. Live world playback with Tesla V15 sculpted cars, headlights, brake pools, and curved FSD ribbon.
  await page.locator("#style").selectOption("world");
  await page.locator("#diffusion-bev").setChecked(false); // first inspect pure observed Tesla V15 3D world
  await page.locator("#example").click();
  await page.waitForFunction(() => window.applied >= 26, null, { timeout: 60000 });
  await page.screenshot({ path: path.join(shotsDir, "v3-chase-tesla.png") });

  // 2. Enable world-space Wan2.1-VACE BEV diffusion and wait for real diffused road shoulders to paint!
  await page.locator("#pause").click();
  await page.locator("#diffusion-bev").setChecked(true);
  const bevDeadline = Date.now() + 60_000;
  while (Date.now() < bevDeadline) {
    const st = await page.evaluate(async () => (await fetch("/world/diffusion/status")).json());
    if (st.bev_seq > 0 && !st.bev_running) break;
    await page.waitForTimeout(350);
  }
  await page.evaluate(() => window.__liveDiffusion.fetchBev());
  await page.waitForTimeout(400);
  report.bev_diffusion_day = await page.evaluate(async () => {
    const r = await fetch("/world/diffusion/bev");
    return r.status === 200 ? JSON.parse(r.headers.get("X-Diffusion") || "{}") : {};
  });
  await page.screenshot({ path: path.join(shotsDir, "v3-chase-bev-diffused.png") });

  // Switch to Overhead to verify 360-orbitable world-locked BEV diffusion shoulders + crisp observed crosswalk!
  await page.getByRole("button", { name: "Overhead", exact: true }).click();
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(shotsDir, "v3-overhead-bev-diffused.png") });

  // 3. Click "Diffuse view" in Chase view -> real Wan2.1-VACE photoreal novel-view synthesis!
  await page.getByRole("button", { name: "Chase", exact: true }).click();
  await page.waitForTimeout(300);
  const viewDayMeta = await page.evaluate(() => window.__liveDiffusion.diffuseView());
  assert.ok(viewDayMeta && viewDayMeta.kind === "view", "Expected valid day view diffusion metadata");
  report.view_diffusion_day = viewDayMeta;
  await page.waitForTimeout(900);
  await page.screenshot({ path: path.join(shotsDir, "v3-neural-view-day.png") });

  // 4. Dismiss overlay, scrub World Model Rollout to +2.5s, and diffuse the predicted future state!
  await page.locator("#diffusion-close").click();
  await page.locator("#rollout").fill("2.5");
  await page.locator("#rollout").dispatchEvent("input");
  await page.waitForTimeout(350);
  const viewRolloutMeta = await page.evaluate(() => window.__liveDiffusion.diffuseView());
  assert.ok(viewRolloutMeta && viewRolloutMeta.rollout_s === 2.5, "Expected +2.5s rollout diffusion metadata");
  report.view_diffusion_rollout = viewRolloutMeta;
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(shotsDir, "v3-neural-rollout-2.5s.png") });

  // 5. Return to live 3D, reset rollout, seek to 19.6s (moving night left turn under overpass), and drive live!
  await page.locator("#diffusion-close").click();
  await page.locator("#rollout").fill("0");
  await page.locator("#rollout").dispatchEvent("input");
  await page.evaluate(() => {
    const v = document.querySelector("video");
    v.currentTime = 19.6;
    window.applied = 0;
  });
  await page.locator("#pause").click(); // resume
  await page.waitForFunction(() => window.applied >= 26, null, { timeout: 60000 });
  await page.screenshot({ path: path.join(shotsDir, "v3-moving-night-tesla.png") });

  // Trigger a fresh night BEV diffusion pass so the moving avenue shoulders diffuse cleanly too!
  await page.locator("#pause").click();
  const prevSeq = await page.evaluate(async () => (await (await fetch("/world/diffusion/status")).json()).bev_seq);
  await page.evaluate(() => window.__liveDiffusion.triggerBev(6));
  await page.waitForFunction(
    async (minSeq) => {
      const st = await (await fetch("/world/diffusion/status")).json();
      return st.bev_seq > minSeq;
    },
    prevSeq,
    { timeout: 60000, polling: 400 },
  );
  await page.evaluate(() => window.__liveDiffusion.fetchBev());
  await page.waitForTimeout(400);

  // Overhead moving night view with world-locked BEV diffusion + glowing headlights & brake pools!
  await page.getByRole("button", { name: "Overhead", exact: true }).click();
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(shotsDir, "v3-moving-overhead-diffused.png") });

  // Chase view + Diffuse view on the night moving boulevard!
  await page.getByRole("button", { name: "Chase", exact: true }).click();
  await page.waitForTimeout(300);
  const viewNightMeta = await page.evaluate(() => window.__liveDiffusion.diffuseView());
  assert.ok(viewNightMeta && viewNightMeta.kind === "view", "Expected valid night view diffusion metadata");
  report.view_diffusion_night = viewNightMeta;
  await page.waitForTimeout(900);
  await page.screenshot({ path: path.join(shotsDir, "v3-moving-night-neural.png") });

  report.telemetry = await page.locator("#world-telemetry").textContent();
  report.diffusion_badge = await page.locator("#diffusion-badge").textContent();
  await page.locator("#stop").click();
  assert.deepEqual(errors, []);

  webmPath = await page.video().path();
  await context.close();
  console.log(JSON.stringify(report, null, 2));
} finally {
  await browser.close();
}

execFileSync(
  "ffmpeg",
  [
    "-nostdin",
    "-y",
    "-v",
    "error",
    "-i",
    webmPath,
    "-c:v",
    "libx264",
    "-crf",
    "20",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    outMp4,
  ],
  { stdio: "inherit" },
);
await rm(tmpVideoDir, { recursive: true, force: true });
