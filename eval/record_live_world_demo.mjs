// Record an actual Chrome WebGL2 demo video of the live 4D World Model playing exports/street-view/front-camera.mp4
// (stopped intersection + crossing traffic + 360° drag orbit + +2.5s forward rollout + moving night left turn + Overhead)
// Usage: node eval/record_live_world_demo.mjs [http://127.0.0.1:7786] [exports/street-view/live-world-demo.mp4] [exports/street-view/live-world-shots]
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdir, rm } from "node:fs/promises";
import path from "node:path";
import { chromium } from "@playwright/test";

const url = process.argv[2] || "http://127.0.0.1:7786";
const outMp4 = process.argv[3] || "exports/street-view/live-world-demo.mp4";
const shotsDir = process.argv[4] || "exports/street-view/live-world-shots";
const tmpVideoDir = path.join(path.dirname(outMp4), "_rec_tmp");

await mkdir(shotsDir, { recursive: true });
await rm(tmpVideoDir, { recursive: true, force: true });
await mkdir(tmpVideoDir, { recursive: true });

const browser = await chromium.launch({
  channel: "chrome",
  args: ["--force_high_performance_gpu"],
});

let webmPath;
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

  // 1. Live world playing the busy intersection (crossing scooters/cars, solid BEV road, carved ghosts).
  await page.locator("#style").selectOption("world");
  await page.locator("#example").click();
  await page.waitForFunction(() => window.applied >= 32, null, { timeout: 60000 });
  await page.screenshot({ path: path.join(shotsDir, "v2-chase-intersection.png") });

  // 2. Smooth 360-style interactive pointer drag orbit while running live!
  const box = await page.locator("#stage").boundingBox();
  await page.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.25, box.y + box.height * 0.42, { steps: 18 });
  await page.mouse.up();
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(shotsDir, "v2-orbited-live.png") });

  // 3. Switch to Overhead view to inspect continuous BEV crosswalks & lane geometry.
  await page.getByRole("button", { name: "Overhead", exact: true }).click();
  await page.waitForTimeout(900);
  await page.screenshot({ path: path.join(shotsDir, "v2-overhead-bev.png") });

  // 4. Pause & test World Model interactive forward rollout (+0.0s -> +2.5s).
  await page.getByRole("button", { name: "Chase", exact: true }).click();
  await page.locator("#pause").click();
  for (const val of ["0.5", "1", "1.5", "2", "2.5"]) {
    await page.locator("#rollout").fill(val);
    await page.locator("#rollout").dispatchEvent("input");
    await page.waitForTimeout(220);
  }
  await page.screenshot({ path: path.join(shotsDir, "v2-rollout-2.5s.png") });
  await page.locator("#rollout").fill("0");
  await page.locator("#rollout").dispatchEvent("input");

  // 5. Seek to 19.6s (moving night left turn under overpass) and record live driving!
  await page.evaluate(() => {
    const v = document.querySelector("video");
    v.currentTime = 19.6;
    window.applied = 0;
  });
  await page.locator("#pause").click(); // resume
  await page.waitForFunction(() => window.applied >= 45, null, { timeout: 60000 });
  await page.screenshot({ path: path.join(shotsDir, "v2-moving-turn.png") });
  await page.getByRole("button", { name: "Overhead", exact: true }).click();
  await page.waitForTimeout(1000);
  await page.screenshot({ path: path.join(shotsDir, "v2-moving-overhead.png") });

  const telemetry = await page.locator("#world-telemetry").textContent();
  await page.locator("#stop").click();
  assert.deepEqual(errors, []);

  webmPath = await page.video().path();
  await context.close();
  console.log(JSON.stringify({ recorded: true, telemetry, outMp4, shotsDir }, null, 2));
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
