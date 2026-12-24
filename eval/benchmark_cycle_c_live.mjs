// Cycle C repeatable RTX 5070 Live World benchmark & visual video inspection harness.
// Evaluates:
// 1. History slot sweep (1, 3, 5, 8) on front-camera.mp4 (cut, stopped motion, turn) at equal resolution.
// 2. Live vs Buffered (+500 ms) playback timing, delay pill, PiP sync, and deadline behavior.
// 3. Indoor handheld walk (DAYCUBE_EVAL_WALK): scene classification, wall/railing preservation, walk camera.
// 4. Fixed-height (0, 0.25, 0.50, 1.0 m) vs Adaptive camera offset invariance and reporting.
// 5. Two-minute real sequence memory/latency plateau (DAYCUBE_EVAL_LONG, 128 s) and visual frame captures.
//
// Usage: node eval/benchmark_cycle_c_live.mjs [--mode all|sweep|long] [--out exports/world-plan/cycle-c-live-bench.json]
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { setTimeout as wait } from "node:timers/promises";
import { chromium } from "@playwright/test";

const args = process.argv.slice(2);
function argValue(flag, fallback) {
  const idx = args.indexOf(flag);
  return idx >= 0 && args[idx + 1] ? args[idx + 1] : fallback;
}
const mode = argValue("--mode", "all");
const outPath = argValue("--out", "exports/world-plan/cycle-c-live-bench.json");
const shotDir = argValue("--shots", "exports/world-plan/cycle-c-shots");
const port = argValue("--port", "17936");
const url = "http://127.0.0.1:" + port;
const viewport = { width: 1280, height: 760 };

const streetVideo = "exports/street-view/front-camera.mp4";
// The owner's recordings, private and not in the repository (eval/recordings.py): a pass whose variable is not set is left out.
const walkVideo = process.env.DAYCUBE_EVAL_WALK ? path.join(process.env.DAYCUBE_EVAL_WALK, "video.mp4") : "";
const longVideo = process.env.DAYCUBE_EVAL_LONG ?? ""; // a two-minute walk outdoors
const vlogVideo = process.env.DAYCUBE_EVAL_VLOG ?? "";

await mkdir(path.dirname(outPath), { recursive: true });
await mkdir(shotDir, { recursive: true });

const trackedFiles = [
  streetVideo,
  "apps/live-preview/world-history.js",
  "apps/live-preview/world.js",
  "apps/live-preview/scene.js",
  "apps/live-preview/preview.js",
  "apps/live-preview/index.html",
  "services/recon/odometry.py",
  "services/recon/rolling_world.py",
  "services/recon/world_engine.py",
  "packages/schemas/preview_world.schema.json",
  "eval/benchmark_cycle_c_live.mjs",
];
const sha256 = {};
for (const file of trackedFiles) {
  if (existsSync(file)) {
    sha256[file] = createHash("sha256").update(await readFile(file)).digest("hex");
  }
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

function summarizeRun(samples, summary, wallMs, shots) {
  for (const sample of samples) {
    assert.equal(sample.meshSeq, sample.displayedSeq, "Mesh must match the displayed map");
    assert.ok(sample.displayedSeq <= sample.seq, "Map must not advance beyond accepted transport");
    if (sample.timingMode === "live") assert.equal(sample.displayedSeq, sample.seq);
  }
  const warm = samples.slice(3);
  const intervals = warm.slice(1).map((v, k) => v.appliedMs - warm[k].appliedMs);
  const prevAgeNext = warm.slice(1).map((v, k) => Math.max(0, v.videoAtApply - warm[k].mediaTimeS) * 1000);
  const spanMs = warm.length >= 2 ? warm[warm.length - 1].appliedMs - warm[0].appliedMs : 1;
  const peakHistoryBytes = Math.max(0, ...samples.map((s) => s.historyBytes || 0));
  const totalCarvedThisRun = samples.reduce((acc, s) => acc + (s.historyCarved || 0), 0);
  const frozenFrames = samples.filter((s) => s.mapFrozen).length;
  const residualSum = samples.reduce((acc, s) => acc + (s.residualMotionPixels || 0), 0);
  const cutCount = samples.filter((s) => s.reset && s.resetReason === "cut").length;
  const sceneCounts = {};
  for (const s of warm) {
    const st = s.displayedSceneType ?? "unknown";
    sceneCounts[st] = (sceneCounts[st] || 0) + 1;
  }
  const dominantScene =
    Object.entries(sceneCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || summary.sceneType;
  return {
    total_samples: samples.length,
    warm_samples: warm.length,
    wall_s: +(wallMs / 1000).toFixed(2),
    applied_per_s: intervals.length ? +((1000 * intervals.length) / spanMs).toFixed(2) : 0,
    scene_type: dominantScene,
    scene_type_counts: sceneCounts,
    timing_mode: summary.timingMode,
    history_slots_limit: summary.history.maxSlots,
    max_active_history_slots: Math.max(0, ...samples.map((s) => s.historySlotsActive || 0)),
    max_rendered_history_slots: Math.max(0, ...samples.map((s) => s.historyRendered || 0)),
    peak_history_mib: +(peakHistoryBytes / (1024 * 1024)).toFixed(2),
    total_history_carved_vertices: totalCarvedThisRun,
    total_residual_motion_pixels: residualSum,
    frozen_bad_pose_frames: frozenFrames,
    cut_resets: cutCount,
    coverage_fraction: summarize(warm.map((v) => v.coverageFraction)),
    stretch_fraction: summarize(warm.map((v) => v.stretchFraction)),
    pose_quality: summarize(warm.map((v) => v.poseQuality)),
    reproj_error_px: summarize(warm.map((v) => v.reprojErrorPx)),
    source_age_at_apply_ms: summarize(warm.map((v) => v.sourceAgeAtApplyMs)),
    displayed_age_at_apply_ms: summarize(warm.map((v) => v.displayedAgeAtApplyMs)),
    prev_source_age_at_next_update_ms: summarize(prevAgeNext),
    inference_ms: summarize(warm.map((v) => v.inferenceMs)),
    callback_to_applied_ms: summarize(warm.map((v) => v.callbackToAppliedMs)),
    draw_cadence: {
      render_frames: summary.render.renderFrames,
      accepted_frame_draws: summary.render.acceptedFrameDraws,
      reprojected_draws: summary.render.reprojectedDraws,
      draw_fps: summary.render.drawFps,
      median_draw_interval_ms: summary.render.medianDrawIntervalMs,
      p95_draw_interval_ms: summary.render.p95DrawIntervalMs,
    },
    buffered_timeline: summary.timeline,
    generated_completions: summary.generatedCompletions,
    camera: summary.camera,
    shots,
  };
}

async function runVideoPass(
  page,
  {
    tag,
    filePath = null,
    historySlots = 5,
    timingMode = "live",
    styleMode = "world",
    inspectLayer = "composite",
    adaptiveCamera = false,
    shotTimes = [],
    maxDurationS = 40,
    captureLayersAt = null,
  },
) {
  await page.locator("#style").selectOption(styleMode);
  await page.locator("#history-slots").selectOption(String(historySlots));
  await page.locator("#inspect-layer").selectOption(inspectLayer);
  await page.locator(`[data-timing="${timingMode}"]`).click();
  const adaptBox = page.locator("#adaptive-camera");
  if ((await adaptBox.isChecked()) !== adaptiveCamera) await adaptBox.click();
  await page.locator('[data-view="chase"]').click();
  await page.evaluate((adapt) => {
    window.__liveScene.setCameraPolicy({ fixedMode: !adapt, customOffset: null });
    window.__liveTrace.reset();
  }, adaptiveCamera);

  const t0 = performance.now();
  if (filePath === null) {
    await page.locator("#example").click();
  } else {
    await page.locator("#file").setInputFiles(filePath);
  }

  const captured = new Set();
  const shots = [];
  let layeredDone = false;
  const deadlineMs = performance.now() + (maxDurationS + 35) * 1000;

  while (performance.now() < deadlineMs) {
    const info = await page.evaluate(() => {
      const v = document.querySelector("video");
      const samples = window.__liveTrace.getSamples();
      const last = samples[samples.length - 1] || null;
      const pill = document.querySelector("#delay-pill");
      const pipBuf = document.querySelector("#pip-buffered");
      return {
        videoT: v ? v.currentTime : 0,
        ended: v ? v.ended : false,
        count: samples.length,
        lastTargetT: last ? last.targetTimeS : null,
        lastMediaT: last ? last.mediaTimeS : null,
        delayPillVisible: pill ? !pill.hidden : false,
        delayPillText: pill ? pill.textContent : "",
        pipBufferedVisible: pipBuf ? !pipBuf.hidden : false,
      };
    });

    if (info.lastTargetT !== null) {
      for (const target of shotTimes) {
        if (!captured.has(target) && info.lastTargetT >= target) {
          captured.add(target);
          const fname = `${tag}_t${target.toFixed(1).replace(".", "p")}.png`;
          const fpath = path.join(shotDir, fname);
          await page.screenshot({ path: fpath });
          // Sample canvas coverage (% non-clear pixels) from the WebGL canvas directly.
          const canvasCov = await page.evaluate(() => {
            const c = document.querySelector("#stage canvas");
            if (!c) return null;
            const tmp = document.createElement("canvas");
            tmp.width = 160;
            tmp.height = 95;
            const ctx = tmp.getContext("2d");
            ctx.drawImage(c, 0, 0, 160, 95);
            const data = ctx.getImageData(0, 0, 160, 95).data;
            let nonBg = 0;
            for (let i = 0; i < data.length; i += 4) {
              if (data[i] + data[i + 1] + data[i + 2] > 36) nonBg++;
            }
            return Number(((nonBg / (160 * 95)) * 100).toFixed(1));
          });
          shots.push({
            file: fpath.replace(/\\/g, "/"),
            requestedT: target,
            displayedTargetT: info.lastTargetT,
            ingestMediaT: info.lastMediaT,
            videoT: Number(info.videoT.toFixed(2)),
            canvasNonDarkPct: canvasCov,
            delayPillVisible: info.delayPillVisible,
            pipBufferedVisible: info.pipBufferedVisible,
          });
          console.log(`[shot] ${fname} target=${info.lastTargetT}s ingest=${info.lastMediaT}s nonDark=${canvasCov}%`);

          if (captureLayersAt !== null && !layeredDone && Math.abs(target - captureLayersAt) < 0.05) {
            layeredDone = true;
            await page.locator("#pause").click();
            await wait(120);
            for (const layerName of ["observed", "filled", "unknown"]) {
              await page.locator("#inspect-layer").selectOption(layerName);
              await wait(80);
              const lfile = `${tag}_t${target.toFixed(1).replace(".", "p")}_layer_${layerName}.png`;
              await page.screenshot({ path: path.join(shotDir, lfile) });
              shots.push({ file: path.join(shotDir, lfile).replace(/\\/g, "/"), layer: layerName, requestedT: target });
            }
            await page.locator("#inspect-layer").selectOption(inspectLayer);
            await page.locator("#pause").click();
          }
        }
      }
    }

    if (info.ended || info.videoT >= maxDurationS) break;
    await wait(90);
  }

  // Verify zero idle draws when paused (or already ended).
  const isEnded = await page.evaluate(() => Boolean(document.querySelector("video")?.ended));
  if (!isEnded) {
    await page.locator("#pause").click();
  }
  await wait(180);
  const drawsAtPause = await page.evaluate(() => window.__liveScene.getFrameCount());
  await wait(320);
  const drawsAfterPause = await page.evaluate(() => window.__liveScene.getFrameCount());
  assert.equal(drawsAfterPause, drawsAtPause, `${tag}: paused view must stop drawing`);

  const { samples, summary } = await page.evaluate(() => ({
    samples: window.__liveTrace.getSamples(),
    summary: window.__liveTrace.getSummary(),
  }));

  await page.locator("#stop").click();
  await wait(250);
  return summarizeRun(samples, summary, performance.now() - t0, shots);
}

const server = spawn(
  "services/recon/.venv/Scripts/python.exe",
  ["services/recon/live_preview.py", "--no-diffusion", "--sample", streetVideo, "--port", port],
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
      const r = await fetch(url + "/world/diffusion/status", { signal: AbortSignal.timeout(700) });
      if (r.ok) {
        statusPayload = await r.json();
        break;
      }
    } catch {}
    await wait(500);
  }
  assert.ok(statusPayload, "Server did not start in time");

  browser = await chromium.launch({ channel: "chromium", args: ["--force_high_performance_gpu"] });
  const page = await browser.newPage({ viewport });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(url);

  const gpu = await page.evaluate(() => {
    const gl = document.createElement("canvas").getContext("webgl2");
    const info = gl?.getExtension("WEBGL_debug_renderer_info");
    return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : null;
  });

  const report = {
    measured_at: new Date().toISOString(),
    gpu,
    browser: browser.version(),
    viewport: [viewport.width, viewport.height],
    warmup: statusPayload.warmup,
    street_slot_sweep: {},
    street_buffered_500ms: null,
    walk_indoor_comparison: {},
    camera_offset_gate: null,
    long_2min_sequence: null,
    vlog_mixed_sequence: null,
    page_errors: [],
    sha256,
  };

  if (mode === "all" || mode === "sweep") {
    // 1. Sweep 1, 3, 5, 8 history slots on front-camera.mp4 (Live mode) with identical target times.
    for (const slots of [1, 3, 5, 8]) {
      console.log(`\n=== Street Live sweep: historySlots=${slots} ===`);
      report.street_slot_sweep[String(slots)] = await runVideoPass(page, {
        tag: `street_live_s${slots}`,
        filePath: null,
        historySlots: slots,
        timingMode: "live",
        shotTimes: [4.0, 12.0, 20.0, 23.0, 26.0],
        maxDurationS: 30,
        captureLayersAt: slots === 5 ? 23.0 : null,
      });
    }

    // 2. Buffered (+500 ms) mode on front-camera.mp4 with 5 slots + delay pill return-to-Live verification.
    console.log("\n=== Street Buffered (+0.5s) mode ===");
    report.street_buffered_500ms = await runVideoPass(page, {
      tag: "street_buffered_s5",
      filePath: null,
      historySlots: 5,
      timingMode: "buffered",
      shotTimes: [4.0, 20.0, 23.0, 25.0],
      maxDurationS: 30,
      captureLayersAt: 23.0,
    });

    // 3. Indoor handheld walk comparison (1 slot vs 5 slots Live + 5 slots Buffered).
    if (existsSync(walkVideo)) {
      console.log("\n=== Indoor Walk: 1 slot vs 5 slots (Live & Buffered) ===");
      report.walk_indoor_comparison.live_s1 = await runVideoPass(page, {
        tag: "walk_live_s1",
        filePath: walkVideo,
        historySlots: 1,
        timingMode: "live",
        shotTimes: [4.0, 8.8, 10.1, 14.9, 20.0],
        maxDurationS: 25,
      });
      report.walk_indoor_comparison.live_s5 = await runVideoPass(page, {
        tag: "walk_live_s5",
        filePath: walkVideo,
        historySlots: 5,
        timingMode: "live",
        shotTimes: [4.0, 8.8, 10.1, 14.9, 20.0],
        maxDurationS: 25,
        captureLayersAt: 8.8,
      });
      report.walk_indoor_comparison.buffered_s5 = await runVideoPass(page, {
        tag: "walk_buffered_s5",
        filePath: walkVideo,
        historySlots: 5,
        timingMode: "buffered",
        shotTimes: [4.0, 8.8, 14.9],
        maxDurationS: 25,
      });
    }

    // 4. Fixed-height (0, 0.25, 0.50, 1.0 m) vs Adaptive camera offset gate.
    console.log("\n=== Fixed vs Adaptive camera offset gate ===");
    await page.locator("#style").selectOption("world");
    await page.locator("#history-slots").selectOption("5");
    await page.locator('[data-timing="live"]').click();
    await page.evaluate(() => {
      window.__liveScene.setCameraPolicy({ fixedMode: true, customOffset: null });
      window.__liveTrace.reset();
    });
    await page.locator("#example").click();
    await page.waitForFunction(() => window.__liveTrace.getSamples().length >= 6, null, { timeout: 25000 });
    await page.locator("#pause").click();
    await wait(150);

    const fixedChecks = [];
    for (const rise of [0, 0.25, 0.5, 1.0]) {
      const cam = await page.evaluate((h) => {
        window.__liveScene.setCameraPolicy({ fixedMode: true, customOffset: { heightM: h, backM: 2.0 } });
        return window.__liveScene.getCameraReport();
      }, rise);
      assert.equal(cam.fixedMode, true);
      assert.equal(cam.achievedHeightM, rise, `Fixed rise ${rise} m must stay exact`);
      assert.equal(cam.achievedBackM, 2.0, "Fixed back offset must stay exact");
      fixedChecks.push(cam);
    }
    const adaptiveCheck = await page.evaluate(() => {
      window.__liveScene.setCameraPolicy({ fixedMode: false, customOffset: { heightM: 1.0, backM: 2.0 } });
      return window.__liveScene.getCameraReport();
    });
    assert.equal(adaptiveCheck.fixedMode, false);
    assert.equal(adaptiveCheck.requestedHeightM, 1.0);
    assert.ok(typeof adaptiveCheck.achievedHeightM === "number" && adaptiveCheck.achievedHeightM >= 0);
    report.camera_offset_gate = { fixed: fixedChecks, adaptive: adaptiveCheck };
    await page.locator("#stop").click();
    await wait(200);
  }

  if (mode === "all" || mode === "long") {
    // 5. Two-minute real outdoor sequence memory/latency plateau (DAYCUBE_EVAL_LONG, 128 s).
    if (existsSync(longVideo)) {
      console.log("\n=== Two-minute real outdoor walk (128 s plateau test) ===");
      report.long_2min_sequence = await runVideoPass(page, {
        tag: "long_2min_s5",
        filePath: longVideo,
        historySlots: 5,
        timingMode: "live",
        shotTimes: [15.0, 45.0, 75.0, 105.0],
        maxDurationS: 122,
      });
    }
    // 6. Mixed indoor->outdoor street vlog (first 35 s transition with revolving door + street traffic).
    if (existsSync(vlogVideo)) {
      console.log("\n=== Mixed indoor->outdoor vlog (35 s transition) ===");
      report.vlog_mixed_sequence = await runVideoPass(page, {
        tag: "vlog_mixed_s5",
        filePath: vlogVideo,
        historySlots: 5,
        timingMode: "live",
        shotTimes: [5.0, 15.0, 25.0, 32.0],
        maxDurationS: 35,
      });
    }
  }

  report.page_errors = errors;
  assert.deepEqual(errors, [], `Unexpected page errors: ${errors.join("; ")}`);
  await writeFile(outPath, JSON.stringify(report, null, 2) + "\n", "utf8");
  console.log(`\nSaved Cycle C report to ${outPath}`);
} finally {
  await browser?.close();
  server.kill();
}
