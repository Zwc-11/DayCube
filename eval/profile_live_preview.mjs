// Start live-preview.cmd --sample VIDEO first. Measures applied frames, after three warmup updates.
// node eval/profile_live_preview.mjs [http://127.0.0.1:7786] [--shots DIR]
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, readFile } from "node:fs/promises";
import path from "node:path";
import { chromium } from "@playwright/test";

const args = process.argv.slice(2);
const shotsIdx = args.indexOf("--shots");
const shotsDir = shotsIdx >= 0 ? args[shotsIdx + 1] : null;
const url = args.find((a, i) => !a.startsWith("-") && i !== shotsIdx + 1) || "http://127.0.0.1:7786";
if (shotsDir) await mkdir(shotsDir, { recursive: true });

const browser = await chromium.launch({
  channel: "chrome",
  args: [
    "--force_high_performance_gpu",
    "--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream",
  ],
});
try {
  const page = await browser.newPage({ viewport: { width: 1240, height: 800 } });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(url);
  await page.evaluate(() => {
    window.applied = [];
    const time = document.querySelector("#time");
    new MutationObserver(() => {
      if (time.textContent) window.applied.push(performance.now());
    }).observe(time, { childList: true });
  });
  const modes = [];
  for (const [style, traffic] of [
    ["world", true],
    ["world-observed", true],
    ["surface", false],
    ["surface", true],
    ["traffic", true],
  ]) {
    await page.locator("#style").selectOption(style);
    await page.locator("#traffic").setChecked(traffic);
    await page.evaluate(() => {
      window.applied = [];
    });
    await page.locator("#example").click();
    await page.waitForFunction(() => window.applied.length >= 43, null, { timeout: 90000 });
    const intervals = await page.evaluate(() =>
      window.applied.slice(3, 43).map((t, i) => t - window.applied[i + 2]),
    );
    const rate = (1000 * intervals.length) / intervals.reduce((a, b) => a + b);
    intervals.sort((a, b) => a - b);
    const telemetry = await page.locator("#world-telemetry").textContent();
    modes.push({
      style,
      traffic,
      intervals: intervals.length,
      updates_per_s: +rate.toFixed(2),
      median_ms: +intervals[Math.floor(intervals.length / 2)].toFixed(1),
      p95_ms: +intervals[Math.min(intervals.length - 1, Math.floor(intervals.length * 0.95))].toFixed(1),
      telemetry: style.startsWith("world") ? telemetry : null,
    });
    await page.locator("#pause").click();
    const frozen = await page.locator("#time").textContent();
    // Verify paused view stops drawing once settled.
    const framesAtPause = await page.evaluate(() => window.__liveScene.getFrameCount());
    await page.waitForTimeout(350);
    const framesAfterIdle = await page.evaluate(() => window.__liveScene.getFrameCount());
    assert.equal(framesAfterIdle, framesAtPause, `Expected zero idle draws while paused in ${style}`);
    for (const name of ["Overhead", "Driver", "Chase"])
      await page.getByRole("button", { name, exact: true }).click();
    assert.equal(await page.locator("#time").textContent(), frozen);

    if (shotsDir && style === "world") {
      await page.screenshot({ path: path.join(shotsDir, "world-chase.png") });
      await page.getByRole("button", { name: "Overhead", exact: true }).click();
      await page.waitForTimeout(100);
      await page.screenshot({ path: path.join(shotsDir, "world-overhead.png") });
      await page.getByRole("button", { name: "Chase", exact: true }).click();
      // Test interactive pointer drag orbit on the canvas and assert angle changes.
      const orbitBefore = await page.locator("#orbit").inputValue();
      const box = await page.locator("#stage").boundingBox();
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width / 2 - 150, box.y + box.height / 2 - 30, { steps: 8 });
      await page.mouse.up();
      await page.waitForTimeout(100);
      const orbitAfter = await page.locator("#orbit").inputValue();
      assert.notEqual(orbitAfter, orbitBefore, "Expected pointer drag to orbit the camera");
      await page.screenshot({ path: path.join(shotsDir, "world-orbit.png") });
      // Also capture a frame during active ego driving & left turn (after the 19.1s scene cut).
      await page.evaluate(() => {
        const v = document.querySelector("video");
        v.currentTime = 20.5;
      });
      await page.locator("#orbit").fill("18");
      await page.locator("#orbit").dispatchEvent("input");
      await page.evaluate(() => {
        window.applied = [];
      });
      await page.locator("#pause").click(); // resume
      await page.waitForFunction(() => window.applied.length >= 22, null, { timeout: 60000 });
      await page.locator("#pause").click();
      await page.waitForTimeout(120);
      await page.screenshot({ path: path.join(shotsDir, "world-moving-turn.png") });
    } else if (shotsDir && style === "world-observed") {
      await page.screenshot({ path: path.join(shotsDir, "world-observed.png") });
    }

    await page.locator("#stop").click();
  }
  const renderer = await page.evaluate(() => {
    const gl = document.querySelector("#stage canvas").getContext("webgl2");
    return gl.getParameter(gl.getExtension("WEBGL_debug_renderer_info").UNMASKED_RENDERER_WEBGL);
  });
  await page.locator("#devices").click();
  await page.locator("#connect").click();
  await page.waitForFunction(() => document.querySelector("#empty").hidden);
  const track = await page.evaluateHandle(
    () => document.querySelector("video").srcObject.getVideoTracks()[0],
  );
  await page.locator("#pause").click();
  assert.equal(await track.evaluate((t) => t.enabled), false);
  await page.locator("#pause").click();
  assert.equal(await track.evaluate((t) => t.enabled), true);
  await page.locator("#stop").click();
  assert.equal(await track.evaluate((t) => t.readyState), "ended");
  assert.deepEqual(errors, []);
  const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");
  const sources = {};
  for (const file of [
    "apps/live-preview/preview.js",
    "apps/live-preview/scene.js",
    "apps/live-preview/world.js",
    "apps/live-preview/world-protocol.js",
    "apps/live-preview/actors.js",
    "services/recon/live_preview.py",
    "services/recon/world_engine.py",
    "services/recon/rolling_world.py",
    "services/recon/odometry.py",
    "services/recon/actor_tracker.py",
    "services/recon/street_objects.py",
  ]) {
    sources[file] = hash(await readFile(file));
  }
  const sample = await fetch(new URL("/sample", url));
  assert.ok(sample.ok);
  console.log(
    JSON.stringify(
      {
        renderer,
        browser: browser.version(),
        viewport: [1240, 800],
        warmup_updates: 3,
        sample_sha256: hash(Buffer.from(await sample.arrayBuffer())),
        sources,
        modes,
        camera: "Chromium simulated camera, start/pause/resume/stop",
      },
      null,
      2,
    ),
  );
} finally {
  await browser.close();
}
