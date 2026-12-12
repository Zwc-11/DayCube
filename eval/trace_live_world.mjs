// Cycle A repeatable browser trace & gate verification on the local live-preview server.
// Verifies: warm-up, single-packet DCW3 identity & predecessor continuity, Play 1 (cold) + Play 2 (warm),
// cut-recovery traces, competing two-tab rejection, seek/rewind generation bump, dropped-delta recovery,
// and paused zero-draw idle behavior.
// Usage: node eval/trace_live_world.mjs [exports/world-plan/cycle-a-trace.json]
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { setTimeout as wait } from "node:timers/promises";
import { chromium } from "@playwright/test";

const outPath = process.argv[2] || "exports/world-plan/cycle-a-trace.json";
const video = "exports/street-view/front-camera.mp4";
const port = "17932";
const url = "http://127.0.0.1:" + port;
const viewport = { width: 1240, height: 800 };

const trackedFiles = [
  video,
  "apps/live-preview/preview.js",
  "apps/live-preview/world.js",
  "apps/live-preview/scene.js",
  "apps/live-preview/world-protocol.js",
  "apps/live-preview/actors.js",
  "services/recon/live_preview.py",
  "services/recon/world_engine.py",
  "services/recon/rolling_world.py",
  "services/recon/odometry.py",
  "services/recon/actor_tracker.py",
  "services/recon/street_objects.py",
  "packages/schemas/preview_world.schema.json",
  "packages/schemas/preview_diffusion.schema.json",
  "eval/trace_live_world.mjs",
];
const sha256 = {};
for (const file of trackedFiles) {
  sha256[file] = createHash("sha256").update(await readFile(file)).digest("hex");
}

function summarize(values) {
  const valid = values.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
  if (!valid.length) return { median: null, p95: null, p99: null, max: null };
  const round = (n) => Math.round(n * 10) / 10;
  const pick = (q) => valid[Math.min(valid.length - 1, Math.max(0, Math.ceil(q * valid.length) - 1))];
  return {
    median: round(pick(0.5)),
    p95: round(pick(0.95)),
    p99: round(pick(0.99)),
    max: round(valid[valid.length - 1]),
  };
}

function verifyPredecessorChain(samples) {
  assert.ok(samples.length > 35, `Expected >35 samples, got ${samples.length}`);
  let prevGen = null;
  let prevSeq = null;
  for (const s of samples) {
    assert.equal(s.packetFormat, "DCW3", `Expected DCW3 packet format, got ${s.packetFormat}`);
    assert.equal(s.meshGeneration, s.generation, "Mesh generation must equal world generation");
    assert.equal(s.meshSeq, s.seq, "Mesh seq must equal world seq");
    assert.ok(s.sourceFrameId >= 0, "Expected non-negative sourceFrameId");
    if (s.reset) {
      assert.equal(s.seq, 0, "Reset frame must have seq=0");
      assert.equal(s.baseSeq, null, "Reset frame must have baseSeq=null");
      if (prevGen !== null) {
        assert.ok(s.generation > prevGen, `Reset generation ${s.generation} must exceed previous ${prevGen}`);
      }
    } else {
      assert.equal(s.generation, prevGen, "Incremental update must stay in same generation");
      assert.equal(s.baseSeq, prevSeq, `Expected baseSeq=${prevSeq}, got ${s.baseSeq}`);
      assert.equal(s.seq, prevSeq + 1, `Expected seq=${prevSeq + 1}, got ${s.seq}`);
    }
    prevGen = s.generation;
    prevSeq = s.seq;
  }
}

function summarizePlay(samples, summary, wallMs) {
  verifyPredecessorChain(samples);
  const warm = samples.slice(3);
  const intervals = warm.slice(1).map((v, k) => v.appliedMs - warm[k].appliedMs);
  const prevAgeNext = warm.slice(1).map((v, k) => Math.max(0, v.videoAtApply - warm[k].mediaTimeS) * 1000);
  return {
    total_samples: samples.length,
    warm_samples: warm.length,
    wall_s: +(wallMs / 1000).toFixed(2),
    first_callback_to_applied_ms: samples[0].callbackToAppliedMs,
    first_shader_compile_ms: summary.render.firstShaderCompileMs,
    session_claim_ms: summary.meta.sessionClaimMs,
    applied_per_s: +(1000 * intervals.length / (warm[warm.length - 1].appliedMs - warm[0].appliedMs)).toFixed(2),
    update_interval_ms: summarize(intervals),
    callback_to_applied_ms: summarize(warm.map((v) => v.callbackToAppliedMs)),
    inference_ms: summarize(warm.map((v) => v.inferenceMs)),
    odometry_ms: summarize(warm.map((v) => v.stagesMs.odometry)),
    source_age_at_apply_ms: summarize(warm.map((v) => v.sourceAgeAtApplyMs)),
    source_age_at_raf_ms: summarize(warm.map((v) => v.sourceAgeAtRafMs)),
    prev_source_age_at_next_update_ms: summarize(prevAgeNext),
    sync_counters: summary.sync.counters,
    cut_traces: summary.cutTraces,
  };
}

const serverStart = performance.now();
const server = spawn(
  "services/recon/.venv/Scripts/python.exe",
  ["services/recon/live_preview.py", "--no-diffusion", "--sample", video, "--port", port],
  {
    stdio: ["ignore", "inherit", "inherit"],
    windowsHide: true,
    env: { ...process.env, HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1", PYTHONUTF8: "1" },
  },
);

let browser;
try {
  let statusPayload = null;
  for (let i = 0; i < 480; i++) {
    if (server.exitCode != null) throw Error("Server exited early: " + server.exitCode);
    try {
      const response = await fetch(url + "/world/diffusion/status", { signal: AbortSignal.timeout(700) });
      if (response.ok) {
        statusPayload = await response.json();
        break;
      }
    } catch {
      // Server still loading models and running synthetic warmup.
    }
    await wait(500);
  }
  assert.ok(statusPayload, "Live preview server did not become ready in time");
  const startupS = +((performance.now() - serverStart) / 1000).toFixed(2);
  assert.equal(statusPayload.warmup?.completed, true, "Expected completed synthetic warmup on server startup");
  assert.equal(statusPayload.warmup?.synthetic, true, "Expected warmup to be flagged synthetic");

  browser = await chromium.launch({ channel: "chromium", args: ["--force_high_performance_gpu"] });
  const context = await browser.newContext({ viewport });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));

  await page.goto(url);
  await page.locator("#style").selectOption("world");
  const gpu = await page.evaluate(() => {
    const gl = document.createElement("canvas").getContext("webgl2");
    const info = gl?.getExtension("WEBGL_debug_renderer_info");
    return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : null;
  });

  // 1. Play 1 (cold browser) and Play 2 (warm repeat).
  const plays = [];
  for (let i = 0; i < 2; i++) {
    await page.evaluate(() => window.__liveTrace.reset());
    const t0 = performance.now();
    await page.locator("#example").click();
    await page.waitForFunction(
      () => window.__liveTrace.getSamples().length > 35 && document.querySelector("video").ended,
      null,
      { timeout: 90000 },
    );
    await page.waitForTimeout(300);
    const { samples, summary } = await page.evaluate(() => ({
      samples: window.__liveTrace.getSamples(),
      summary: window.__liveTrace.getSummary(),
    }));
    plays.push(summarizePlay(samples, summary, performance.now() - t0));
  }

  // 2. Cycle A browser gates: two tabs, seek/rewind, forced missing predecessor, and paused zero-draw.
  await page.evaluate(() => window.__liveTrace.reset());
  await page.locator("#example").click();
  await page.waitForFunction(() => window.__liveTrace.getSamples().length >= 8, null, { timeout: 30000 });
  const beforeTab2 = await page.evaluate(() => window.__liveTrace.getSummary());

  // 2a. Competing second tab gets 409 and never resets or advances tab 1.
  const page2 = await context.newPage();
  const errors2 = [];
  page2.on("pageerror", (error) => errors2.push(error.message));
  await page2.goto(url);
  await page2.locator("#style").selectOption("world");
  await page2.locator("#example").click();
  await page2.waitForFunction(() => window.__liveTrace.getSummary().sync.state === "unavailable", null, {
    timeout: 15000,
  });
  const tab2Summary = await page2.evaluate(() => window.__liveTrace.getSummary());
  assert.equal(tab2Summary.sync.state, "unavailable");
  assert.ok(tab2Summary.meta.http409 >= 1, "Expected 409 conflict on competing tab");
  assert.equal(tab2Summary.sampleCount, 0, "Competing tab must not apply world frames");
  await page2.close();
  assert.deepEqual(errors2, []);

  // Verify tab 1 kept the exact same session and generation without being reset by tab 2.
  await page.waitForFunction(
    (minCount) => window.__liveTrace.getSamples().length >= minCount,
    beforeTab2.sampleCount + 3,
    { timeout: 20000 },
  );
  const afterTab2 = await page.evaluate(() => window.__liveTrace.getSummary());
  assert.equal(afterTab2.sync.sessionId, beforeTab2.sync.sessionId);
  assert.equal(afterTab2.sync.appliedGeneration, beforeTab2.sync.appliedGeneration);
  assert.ok(afterTab2.sync.appliedSeq > beforeTab2.sync.appliedSeq);

  // 2b. Rewind / seek bumps generation cleanly with seq=0 and baseSeq=null.
  const genBeforeSeek = afterTab2.sync.appliedGeneration;
  await page.evaluate(() => {
    const v = document.querySelector("video");
    v.currentTime = 0.25;
  });
  await page.waitForFunction(
    (prevGen) => {
      const s = window.__liveTrace.getSummary().sync;
      return s.appliedGeneration !== null && s.appliedGeneration > prevGen && s.appliedSeq >= 1;
    },
    genBeforeSeek,
    { timeout: 20000 },
  );
  const afterSeek = await page.evaluate(() => window.__liveTrace.getSummary());
  assert.ok(afterSeek.sync.appliedGeneration > genBeforeSeek, "Seek must advance server generation");

  // 2c. Inject one missing-predecessor delta reply via route interception -> client rejects without mutating & resyncs.
  let injectedGap = false;
  await page.route("**/world/frame*", async (route) => {
    const response = await route.fetch();
    if (!injectedGap && response.status() === 200) {
      const raw = response.headers()["x-world"];
      if (raw) {
        const meta = JSON.parse(raw);
        if (!meta.reset) {
          injectedGap = true;
          const forged = { ...meta, seq: meta.seq + 5, base_seq: meta.seq + 4 };
          const headers = { ...response.headers(), "x-world": JSON.stringify(forged) };
          await route.fulfill({ status: 200, headers, body: await response.body() });
          return;
        }
      }
    }
    await route.fulfill({ response });
  });
  const genBeforeGap = afterSeek.sync.appliedGeneration;
  await page.waitForFunction(
    (prevGen) => {
      const s = window.__liveTrace.getSummary().sync;
      return s.counters.missingPredecessors >= 1 && s.appliedGeneration > prevGen && s.state === "live";
    },
    genBeforeGap,
    { timeout: 25000 },
  );
  await page.unroute("**/world/frame*");
  const afterGap = await page.evaluate(() => window.__liveTrace.getSummary());
  assert.ok(injectedGap, "Expected forged missing-predecessor packet to be intercepted");
  assert.ok(afterGap.sync.counters.missingPredecessors >= 1);
  assert.ok(afterGap.sync.appliedGeneration > genBeforeGap, "Missing predecessor must trigger clean reset recovery");

  // 2d. Pause stops drawing while idle.
  await page.locator("#pause").click();
  await page.waitForTimeout(200);
  const framesAtPause = await page.evaluate(() => window.__liveScene.getFrameCount());
  await page.waitForTimeout(400);
  const framesAfterIdle = await page.evaluate(() => window.__liveScene.getFrameCount());
  assert.equal(framesAfterIdle, framesAtPause, "Paused view must stop drawing");

  await page.locator("#stop").click();
  assert.deepEqual(errors, []);

  const report = {
    measured_at: new Date().toISOString(),
    gpu,
    browser: browser.version(),
    viewport: [viewport.width, viewport.height],
    startup_s: startupS,
    model_load_ms: statusPayload.model_load_ms ?? null,
    server_warmup: statusPayload.warmup,
    plays,
    gates: {
      two_tabs_409_isolated: true,
      seek_generation_bump: { before: genBeforeSeek, after: afterSeek.sync.appliedGeneration },
      missing_predecessor_recovery: {
        before: genBeforeGap,
        after: afterGap.sync.appliedGeneration,
        missing_predecessors: afterGap.sync.counters.missingPredecessors,
      },
      paused_zero_idle_draws: true,
      page_errors: errors.length,
    },
    sha256,
  };
  await mkdir(path.dirname(outPath), { recursive: true });
  await writeFile(outPath, JSON.stringify(report, null, 2) + "\n", "utf8");
  console.log(JSON.stringify(report, null, 2));
} finally {
  await browser?.close();
  server.kill();
}
