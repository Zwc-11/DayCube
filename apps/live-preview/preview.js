import { createScene } from "./scene.js";
import { defaultFov, fitScale, maxReferences, referenceAt } from "./calibration.js";
import { createWorldSyncTracker, unpackWorldDelta, unpackWorldFramePacket } from "./world-protocol.js";
import { createBufferedTimeline } from "./world-history.js";

const $ = (selector) => document.querySelector(selector);
const video = $("video"),
  pipBuffered = $("#pip-buffered"),
  pipBufferedCtx = pipBuffered ? pipBuffered.getContext("2d", { alpha: false }) : null,
  status = $("#status"),
  camera = $("#camera"),
  stage = $("#stage");
const color = document.createElement("canvas"),
  small = document.createElement("canvas"),
  inFlightColor = document.createElement("canvas");
const colorContext = color.getContext("2d", { alpha: false });
const smallContext = small.getContext("2d", { alpha: false });
const inFlightContext = inFlightColor.getContext("2d", { alpha: false });
const acceptedColor = document.createElement("canvas");
const acceptedContext = acceptedColor.getContext("2d", { alpha: false });
const referenceCanvas = $("#reference-image");
const referenceContext = referenceCanvas.getContext("2d", { alpha: false });
const frozenColor = document.createElement("canvas");

const MAX_TRACE_SAMPLES = 2000;
const MAX_TRACE_EVENTS = 500;
const clientId =
  typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `tab-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

const syncTracker = createWorldSyncTracker();
const bufferedTimeline = createBufferedTimeline({
  lookaheadS: 0.5,
  maxDeadlineS: 1.0,
  hardDropS: 2.0,
  maxEntries: 20,
  maxBytes: 18 * 1024 * 1024,
});
const traceSamples = [];
const traceEvents = [];
const cutTraces = [];
let timingMode = "live"; // "live" | "buffered"
let generatedCompletions = 0;
let lastPublishedDelayMs = 0;
let lastDisplayedTimeS = 0;
let bufferedAudio = null;
let traceMeta = {
  sessionClaimMs: null,
  firstCallbackToAppliedMs: null,
  serverWarmup: null,
  http429: 0,
  http409: 0,
};

function pushBounded(list, item, limit) {
  if (list.length >= limit) list.shift();
  list.push(item);
}

function recordTraceEvent(kind, detail = {}) {
  pushBounded(
    traceEvents,
    {
      atMs: Number(performance.now().toFixed(2)),
      kind,
      ...detail,
    },
    MAX_TRACE_EVENTS,
  );
}

let latest,
  frozen,
  point,
  measuredFov = false,
  hfov = defaultFov,
  scale = 1,
  calibrationRev = 0,
  worldNeedsReset = true,
  activeSessionId = null,
  activeSourceId = "none",
  activeCameraId = "default",
  nextSourceFrameId = 0,
  lastPresentedFrames = null,
  frameAbort = null,
  diffAbort = null,
  diffusionInfo = { available: false, loaded: false, loading: false, model: null, reason: null },
  appliedBevDiffSeq = 0,
  fetchingBevDiff = false,
  diffViewBusy = false,
  diffViewUrl = null,
  statusTimer = 0;
const references = [];

function clearBufferedPresentation() {
  bufferedTimeline.clear();
  lastPublishedDelayMs = 0;
  if (pipBuffered) {
    pipBuffered.hidden = true;
    pipBuffered.width = pipBuffered.height = 0;
  }
  const pill = $("#delay-pill");
  if (pill) pill.hidden = true;
  if (bufferedAudio) {
    bufferedAudio.pause();
    bufferedAudio.removeAttribute("src");
    bufferedAudio.load();
    bufferedAudio = null;
  }
}

function updateDelayPill(plan) {
  const pill = $("#delay-pill");
  if (!pill) return;
  if (timingMode !== "buffered" || !active || !isWorldMode() || !plan) {
    pill.hidden = true;
    return;
  }
  const ms = Math.round(plan.actualDelayMs);
  pill.dataset.state = plan.deadlineMissed ? "late" : "ok";
  const tag = plan.droppedOptional ? "catch-up" : plan.deadlineMissed ? "deadline" : `+${plan.fillEntries.length} fill`;
  pill.textContent = `Buffered · ${ms} ms (${tag}) · Back to Live`;
  pill.hidden = false;
}

function syncBufferedAudio(targetTimeS) {
  if (timingMode !== "buffered" || !running || video.muted || video.srcObject || !video.src) {
    if (bufferedAudio && !bufferedAudio.paused) bufferedAudio.pause();
    return;
  }
  if (!bufferedAudio) {
    bufferedAudio = new Audio(video.src);
    bufferedAudio.preload = "auto";
  }
  if (Math.abs((bufferedAudio.currentTime || 0) - targetTimeS) > 0.18) {
    try {
      bufferedAudio.currentTime = Math.max(0, targetTimeS);
    } catch {
      // Audio element not seekable yet.
    }
  }
  if (bufferedAudio.paused) bufferedAudio.play().catch(() => {});
}

function snapshotBufferedColor(sourceCanvas) {
  const sw = sourceCanvas.width;
  const sh = sourceCanvas.height;
  const scaleDown = Math.min(1, 448 / Math.max(sw, sh));
  const cw = Math.max(32, Math.round(sw * scaleDown));
  const ch = Math.max(32, Math.round(sh * scaleDown));
  const c = document.createElement("canvas");
  c.width = cw;
  c.height = ch;
  c.getContext("2d", { alpha: false }).drawImage(sourceCanvas, 0, 0, cw, ch);
  return { canvas: c, bytes: cw * ch * 4 };
}

function presentPlan(plan) {
  const frame = plan.primary;
  const repeatPrimary = bufferedTimeline.displayed() === frame;
  if (!bufferedTimeline.applyThrough(frame, scene.applyWorldDelta)) {
    // An unapplied predecessor fell out of the bounded queue. A partial map is unsafe to publish.
    clearBufferedPresentation();
    syncTracker.markRecovering("buffered_predecessor_lost");
    worldNeedsReset = true;
    recordTraceEvent("buffered_predecessor_lost", { seq: frame.seq });
    status.textContent = "Resyncing buffered world…";
    return false;
  }
  lastPublishedDelayMs = plan.actualDelayMs;
  lastDisplayedTimeS = plan.targetTimeS;
  // The mesh, actors and HUD share the primary timestamp. Future entries are static fill only.
  scene.updateWorldFrame(frame.meta, null, frame.meshCm, frame.colorCanvas, {
    fillEntries: plan.fillEntries,
    repeatPrimary,
  });
  return true;
}

function clearTransientBuffers() {
  inFlightColor.width = inFlightColor.height = 0;
  scene?.releaseTransientBuffers?.();
}

function abortPendingRequests(reason = "cancelled") {
  if (frameAbort) {
    frameAbort.abort(reason);
    frameAbort = null;
  }
  if (diffAbort) {
    diffAbort.abort(reason);
    diffAbort = null;
  }
}

function invalidateOverlays(reason) {
  const hadOverlay = Boolean(diffViewUrl || diffViewBusy || ( $("#diffusion-overlay") && !$("#diffusion-overlay").hidden ));
  if (diffAbort) {
    diffAbort.abort(reason);
    diffAbort = null;
  }
  closeDiffusionView();
  if (hadOverlay) {
    recordTraceEvent("overlay_invalidated", { reason, viewRev: syncTracker.snapshot().viewRev });
  }
}

async function claimWorldSession(sourceId, cameraId = "default", { takeover = false } = {}) {
  const started = performance.now();
  const query = new URLSearchParams({
    client_id: clientId,
    source_id: sourceId || "default",
    camera_id: cameraId || "default",
    takeover: String(Boolean(takeover)),
  });
  const res = await fetch("/world/session?" + query.toString(), {
    method: "POST",
    signal: AbortSignal.timeout(10000),
  });
  if (res.status === 409) {
    traceMeta.http409++;
    const err = await res.json().catch(() => ({}));
    const msg = err.detail || "Another preview tab owns the live world session.";
    activeSessionId = null;
    syncTracker.markUnavailable(msg);
    recordTraceEvent("session_conflict", { sourceId, cameraId, detail: msg });
    status.textContent = msg;
    return false;
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw Error(err.detail || "Could not claim live world session.");
  }
  const data = await res.json();
  activeSessionId = data.session_id;
  activeSourceId = sourceId || "default";
  activeCameraId = cameraId || "default";
  worldNeedsReset = true;
  appliedBevDiffSeq = 0;
  traceMeta.sessionClaimMs = Number((performance.now() - started).toFixed(2));
  if (data.warmup) traceMeta.serverWarmup = data.warmup;
  syncTracker.beginSession({
    sessionId: activeSessionId,
    sourceId: activeSourceId,
    cameraId: activeCameraId,
    calibrationRev,
  });
  recordTraceEvent("session_claimed", {
    sessionId: activeSessionId,
    generation: data.generation,
    sourceId: activeSourceId,
    cameraId: activeCameraId,
    claimMs: traceMeta.sessionClaimMs,
  });
  return true;
}

function releaseWorldSession({ keepalive = false } = {}) {
  if (!activeSessionId) return;
  const sid = activeSessionId;
  activeSessionId = null;
  syncTracker.markIdle();
  recordTraceEvent("session_released", { sessionId: sid });
  fetch("/world/session/release?session_id=" + encodeURIComponent(sid), {
    method: "POST",
    headers: { "X-World-Session": sid },
    keepalive,
  }).catch(() => {});
}

function isWorldMode() {
  const mode = $("#style").value;
  return mode === "world" || mode === "world-observed";
}

function updateFidelityNote() {
  const mode = $("#style").value;
  if (mode === "world") {
    const diffOn = timingMode === "live" && $("#diffusion-bev")?.checked && diffusionInfo.loaded;
    $("#fidelity").textContent = diffOn
      ? "Observed road and carved 3D surfels stay exact. Wan2.1-VACE diffusion fills unseen shoulders; 3D vehicles and rollouts are tracked estimates."
      : "Rolling static world from observed pixels (free-space carved). 3D vehicle models and ego path are tracked estimates.";
  } else if (mode === "world-observed") {
    $("#fidelity").textContent =
      "Observed pixels only: rolling static surfels with free-space carving + ephemeral current-frame dynamic splats (diffusion hidden).";
  } else if (mode === "traffic") {
    $("#fidelity").textContent = "Positions are estimated. Object shapes, headings and ground height are illustrative.";
  } else {
    $("#fidelity").textContent = "Grid and camera marker are illustrative. Gaps are unseen surfaces.";
  }
}

function updateDiffusionControls() {
  const worldFull = $("#style").value === "world";
  const el = $("#diffusion-status");
  const btn = $("#diffuse-view");
  const chk = $("#diffusion-bev");
  if (chk) {
    chk.disabled = !worldFull || !diffusionInfo.available || timingMode === "buffered";
    chk.title = timingMode === "buffered" ? "The generated road overlay follows the latest Live map." : "";
  }
  if (btn) {
    btn.disabled = !active || !isWorldMode() || !diffusionInfo.available || diffViewBusy;
    btn.textContent = diffViewBusy ? "Diffusing…" : "Diffuse view";
  }
  if (!el) return;
  if (!isWorldMode()) {
    el.hidden = true;
    return;
  }
  el.hidden = false;
  el.title = diffusionInfo.reason || "";
  if (!diffusionInfo.available) {
    el.dataset.state = "off";
    el.textContent = "Diffusion unavailable";
  } else if (diffViewBusy) {
    el.dataset.state = "busy";
    el.textContent = "Wan2.1-VACE diffusing view…";
  } else if (diffusionInfo.loading) {
    el.dataset.state = "loading";
    el.textContent = "Wan2.1-VACE loading…";
  } else if (diffusionInfo.bev_running) {
    el.dataset.state = "busy";
    el.textContent = "Wan2.1-VACE diffusing BEV…";
  } else if (diffusionInfo.loaded) {
    el.dataset.state = "ready";
    const pct =
      typeof diffusionInfo.last_imagined_share === "number"
        ? ` · ${Math.round(diffusionInfo.last_imagined_share * 100)}% imagined`
        : "";
    const tag = diffusionInfo.lora ? "Wan2.1-VACE+LoRA" : "Wan2.1-VACE";
    el.textContent = `${tag} ready${pct}`;
  } else {
    el.dataset.state = "loading";
    el.textContent = "Wan2.1-VACE standby";
  }
  const legend = document.querySelector(".legend");
  if (legend && diffusionInfo.depth_adapter) {
    legend.textContent = "Finetuned depth, evaluation only";
  }
}

function closeDiffusionView() {
  const overlay = $("#diffusion-overlay");
  if (overlay) overlay.hidden = true;
  if (diffViewUrl) {
    URL.revokeObjectURL(diffViewUrl);
    diffViewUrl = null;
  }
}

async function fetchBevDiffusion() {
  if (timingMode !== "live" || fetchingBevDiff || !activeSessionId) return;
  const snap = syncTracker.snapshot();
  if (snap.appliedGeneration === null) return;
  fetchingBevDiff = true;
  const current = generation;
  const reqSessionId = activeSessionId;
  const reqGen = snap.appliedGeneration;
  try {
    const query = new URLSearchParams({
      session_id: reqSessionId,
      generation: String(reqGen),
    });
    const res = await fetch("/world/diffusion/bev?" + query.toString(), { signal: AbortSignal.timeout(15000) });
    if (current !== generation || res.status === 204 || !res.ok) return;
    const rawMeta = res.headers.get("X-Diffusion");
    const seq = Number(res.headers.get("X-Diffusion-Seq") || "0");
    if (!rawMeta) return;
    const meta = JSON.parse(rawMeta);
    const bytes = new Uint8Array(await res.arrayBuffer());
    if (current !== generation || document.hidden || timingMode !== "live") return;
    const check = syncTracker.evaluateOverlayReply(meta);
    if (!check.ok) {
      recordTraceEvent("bev_overlay_rejected", { reason: check.reason, metaGeneration: meta.generation });
      return;
    }
    appliedBevDiffSeq = Math.max(appliedBevDiffSeq, seq);
    generatedCompletions += 1;
    scene.applyDiffusionBev(bytes, meta);
    diffusionInfo.last_imagined_share = meta.imagined_share;
    diffusionInfo.bev_running = false;
    updateDiffusionControls();
    updateFidelityNote();
  } catch {
    // Non-fatal: observed 4D world continues uninterrupted.
  } finally {
    fetchingBevDiff = false;
  }
}

async function pollDiffusionStatus() {
  if (statusTimer) {
    clearTimeout(statusTimer);
    statusTimer = 0;
  }
  try {
    const res = await fetch("/world/diffusion/status", { signal: AbortSignal.timeout(5000) });
    if (res.ok) {
      diffusionInfo = await res.json();
      if (diffusionInfo.warmup && !traceMeta.serverWarmup) traceMeta.serverWarmup = diffusionInfo.warmup;
      updateDiffusionControls();
      updateFidelityNote();
      if (
        active &&
        activeSessionId &&
        $("#style").value === "world" &&
        diffusionInfo.bev_seq > appliedBevDiffSeq &&
        !fetchingBevDiff
      ) {
        fetchBevDiffusion();
      }
      if (!document.hidden && diffusionInfo.available && (!diffusionInfo.loaded || diffusionInfo.bev_running)) {
        statusTimer = setTimeout(pollDiffusionStatus, 2500);
      }
    }
  } catch {
    // Server might be restarting; ignore transient poll failure.
  }
}

async function runDiffuseView() {
  if (!active || !isWorldMode() || diffViewBusy || !diffusionInfo.available || !activeSessionId) return;
  const syncSnap = syncTracker.snapshot();
  if (syncSnap.appliedGeneration === null || syncSnap.appliedSeq === null) {
    status.textContent = "Wait for an accepted live 3D frame before diffusing.";
    return;
  }
  diffViewBusy = true;
  updateDiffusionControls();
  const prevStatus = status.textContent;
  status.textContent = "Wan2.1-VACE diffusing novel view…";
  const current = generation;
  const controller = new AbortController();
  diffAbort = controller;
  const timer = setTimeout(() => controller.abort("timeout"), 120000);
  try {
    const displayed = bufferedTimeline.displayed();
    const refCanvasSource =
      displayed?.colorCanvas ?? (acceptedColor.width > 0 && acceptedColor.height > 0 ? acceptedColor : small);
    const pair = await scene.captureObservedPair(512, 320, refCanvasSource);
    if (!pair || !pair.sceneBlob || !pair.maskBlob) throw Error("No 3D world frame available to diffuse.");
    if (current !== generation || document.hidden || controller.signal.aborted) return null;

    const captureStamp = {
      sessionId: syncSnap.sessionId,
      generation: syncSnap.appliedGeneration,
      worldSeq: displayed?.seq ?? syncSnap.appliedSeq,
      sourceId: syncSnap.sourceId,
      cameraId: syncSnap.cameraId,
      calibrationRev: syncSnap.calibrationRev,
      mediaTimeS: displayed?.mediaTimeS ?? syncSnap.appliedMediaTimeS ?? 0,
      targetTimeS: displayed?.mediaTimeS ?? syncSnap.appliedTargetTimeS ?? 0,
      viewRev: pair.stamp.viewRev,
      rolloutS: pair.stamp.rolloutS,
      viewport: pair.stamp.viewport,
    };

    const sceneBuf = new Uint8Array(await pair.sceneBlob.arrayBuffer());
    const maskBuf = new Uint8Array(await pair.maskBlob.arrayBuffer());
    const refBuf = pair.refBlob ? new Uint8Array(await pair.refBlob.arrayBuffer()) : new Uint8Array(0);
    const packed = new Uint8Array(12 + sceneBuf.byteLength + maskBuf.byteLength + refBuf.byteLength);
    const dv = new DataView(packed.buffer);
    dv.setUint32(0, sceneBuf.byteLength, true);
    dv.setUint32(4, maskBuf.byteLength, true);
    dv.setUint32(8, refBuf.byteLength, true);
    packed.set(sceneBuf, 12);
    packed.set(maskBuf, 12 + sceneBuf.byteLength);
    if (refBuf.byteLength) packed.set(refBuf, 12 + sceneBuf.byteLength + maskBuf.byteLength);

    const query = new URLSearchParams({
      width: "512",
      height: "320",
      steps: "8",
      guidance: "4.5",
      rollout_s: captureStamp.rolloutS.toFixed(1),
      session_id: captureStamp.sessionId,
      generation: String(captureStamp.generation),
      world_seq: String(captureStamp.worldSeq),
      source_id: captureStamp.sourceId || "default",
      camera_id: captureStamp.cameraId || "default",
      calibration_rev: String(captureStamp.calibrationRev),
      media_time_s: String(captureStamp.mediaTimeS),
      target_time_s: String(captureStamp.targetTimeS),
      view_rev: String(captureStamp.viewRev),
      viewport_w: String(Math.max(1, Math.round(captureStamp.viewport[0] || 512))),
      viewport_h: String(Math.max(1, Math.round(captureStamp.viewport[1] || 320))),
      format: "png",
    });
    const res = await fetch("/world/diffusion/view?" + query.toString(), {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-World-Session": captureStamp.sessionId,
      },
      body: packed,
      signal: controller.signal,
    });
    if (current !== generation || document.hidden || controller.signal.aborted) return null;
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw Error(err.detail || "Diffusion view request failed.");
    }
    const meta = JSON.parse(res.headers.get("X-Diffusion") || "{}");
    const jpg = await res.blob();
    if (current !== generation || document.hidden || controller.signal.aborted) return null;
    const verdict = syncTracker.evaluateOverlayReply(meta, captureStamp, bufferedTimeline.displayed()?.seq);
    if (!verdict.ok) {
      recordTraceEvent("view_overlay_rejected", { reason: verdict.reason, captureStamp, meta });
      status.textContent = "Discarded stale diffused view (scene changed)";
      return null;
    }
    closeDiffusionView();
    diffViewUrl = URL.createObjectURL(jpg);
    $("#diffusion-img").src = diffViewUrl;
    $("#diffusion-img").style.opacity = $("#diffusion-opacity").value;
    const pct = Math.round((meta.imagined_share ?? 0) * 100);
    const rolloutTag = (meta.rollout_s ?? 0) > 0 ? ` · +${meta.rollout_s.toFixed(1)}s rollout` : "";
    const secs = ((meta.inference_ms ?? 0) / 1000).toFixed(1);
    $("#diffusion-badge").textContent = `Illustrative (synthetic) · Wan2.1-VACE · Generated ${pct}%${rolloutTag} · ${secs}s · observed exact`;
    $("#diffusion-overlay").hidden = false;
    generatedCompletions += 1;
    diffusionInfo.loaded = true;
    diffusionInfo.last_imagined_share = meta.imagined_share;
    status.textContent = `Diffused view ready (${secs}s · ${pct}% imagined)`;
    return meta;
  } catch (error) {
    if (error?.name !== "AbortError") {
      status.textContent = error.message || String(error);
    }
    return null;
  } finally {
    clearTimeout(timer);
    if (diffAbort === controller) diffAbort = null;
    diffViewBusy = false;
    updateDiffusionControls();
    if (status.textContent === "Wan2.1-VACE diffusing novel view…") status.textContent = prevStatus;
  }
}

function updateFsdHud(meta) {
  const speedEl = $("#hud-speed");
  const gearP = $("#hud-gear-p");
  const gearD = $("#hud-gear-d");
  const noteEl = $("#hud-motion-note");
  const turnIcon = $("#hud-turn-icon");
  if (!speedEl) return;
  if (!meta || !isWorldMode()) {
    speedEl.textContent = "0";
    if (gearP) gearP.dataset.active = "true";
    if (gearD) gearD.dataset.active = "false";
    if (noteEl) noteEl.textContent = active ? "Live" : "Ready";
    if (turnIcon) turnIcon.style.transform = "rotate(0deg)";
    return;
  }
  const { ego } = meta;
  const kmh = Math.round(Math.max(0, ego.speed_mps) * 3.6);
  const moving = ego.motion_state === "moving" && kmh >= 1;
  speedEl.textContent = String(kmh);
  if (gearP) gearP.dataset.active = active ? "false" : "true";
  if (gearD) gearD.dataset.active = active ? "true" : "false";
  const yawRate = ego.yaw_rate_rps ?? 0;
  const turnDeg = Math.max(-42, Math.min(42, -yawRate * 110));
  if (turnIcon) turnIcon.style.transform = `rotate(${turnDeg.toFixed(1)}deg)`;
  if (noteEl) {
    if (ego.motion_state === "cut") noteEl.textContent = "Scene cut";
    else if (moving && yawRate > 0.08) noteEl.textContent = "Turning left";
    else if (moving && yawRate < -0.08) noteEl.textContent = "Turning right";
    else if (moving) noteEl.textContent = "Cruising";
    else noteEl.textContent = "Holding";
  }
}

function showTelemetry(meta) {
  updateFsdHud(meta);
  const el = $("#world-telemetry");
  if (!el) return;
  if (!meta || !isWorldMode()) {
    el.hidden = true;
    return;
  }
  const { ego, bev, stats, actors } = meta;
  const kmh = Math.round(ego.speed_mps * 3.6);
  const roadM2 = Math.round((stats.bev_cells ?? 0) * (bev?.cell_m ?? 0.2) ** 2);
  const highRisk = actors.filter((a) => (a.risk ?? 0) >= 0.45).length;
  const riskTag = highRisk ? ` · ${highRisk} conflict` : "";
  const motion =
    ego.motion_state === "cut"
      ? "Scene cut · map reset"
      : ego.motion_state === "moving"
        ? `Moving ${kmh} km/h`
        : ego.motion_state === "init"
          ? "Initializing"
          : "Stationary";
  const hist = scene?.getHistoryStats?.();
  const rend = scene?.getRenderStats?.();
  const histTag = hist ? ` · ${hist.activeRenderedHistory + 1}/${hist.maxSlots} views` : "";
  const drawTag = rend?.drawFps ? ` · ${rend.drawFps} draw/s` : "";
  const frozenTag = stats.map_frozen ? " · pose hold" : "";
  el.textContent =
    `${roadM2} m² road · ${stats.active_surfels.toLocaleString()} 3D surfels · ` +
    `${stats.total_carved.toLocaleString()} carved · ${actors.length} tracked${riskTag}${histTag}${drawTag}${frozenTag} · ${motion}`;
  el.hidden = false;
}

function renderLatest() {
  if (!isWorldMode() && latest) {
    scene.update(latest.cm, latest.w, latest.h, acceptedColor, latest.objects, scale, hfov);
  }
}

function showCalibration() {
  const label = references.length
    ? references.length +
      (references.length === 1 ? " reference" : " references") +
      " · " +
      scale.toFixed(3) +
      "× model depth"
    : "Model scale";
  $("#scale-status").textContent = label + " · " + hfov + "° " + (measuredFov ? "entered" : "assumed");
  $("#reset-reference").disabled = !references.length && !measuredFov;
}

function discardReference() {
  frozen = point = undefined;
  $("#reference-panel").hidden = true;
  $("#range").value = "";
}

function resetCalibration() {
  references.length = 0;
  hfov = defaultFov;
  scale = 1;
  measuredFov = false;
  calibrationRev += 1;
  syncTracker.setCalibrationRev(calibrationRev);
  invalidateOverlays("calibration");
  $("#hfov").value = hfov;
  discardReference();
  showCalibration();
}

$("#hfov").onchange = () => {
  try {
    const value = $("#hfov").valueAsNumber;
    scale = fitScale(references, value);
    hfov = value;
    measuredFov = true;
    calibrationRev += 1;
    syncTracker.setCalibrationRev(calibrationRev);
    worldNeedsReset = true;
    invalidateOverlays("calibration");
    showCalibration();
    renderLatest();
  } catch (error) {
    $("#hfov").value = hfov;
    $("#scale-status").textContent = error.message;
  }
};

async function captureReferenceDepth() {
  if (latest) return latest;
  if (!video.videoWidth || !video.videoHeight) return null;
  const ratioScale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
  const w = Math.round(video.videoWidth * ratioScale);
  const h = Math.round(video.videoHeight * ratioScale);
  color.width = w;
  color.height = h;
  colorContext.drawImage(video, 0, 0, w, h);
  const factor = Math.min(1, 384 / Math.max(w, h));
  const dw = Math.round(w * factor);
  const dh = Math.round(h * factor);
  small.width = dw;
  small.height = dh;
  smallContext.drawImage(color, 0, 0, dw, dh);
  const jpeg = await new Promise((resolve) => small.toBlob(resolve, "image/jpeg", 0.9));
  const response = await fetch("/depth?traffic=false", {
    method: "POST",
    headers: { "Content-Type": "image/jpeg" },
    body: jpeg,
    signal: AbortSignal.timeout(30000),
  });
  if (!response.ok) throw Error("Could not measure reference depth while server is busy. Try again.");
  const bytes = await response.arrayBuffer();
  if (bytes.byteLength !== dw * dh * 2) throw Error("Incomplete depth frame.");
  acceptedColor.width = w;
  acceptedColor.height = h;
  acceptedContext.drawImage(color, 0, 0);
  return { cm: new Uint16Array(bytes), w: dw, h: dh, objects: [] };
}

$("#freeze-reference").onclick = async () => {
  try {
    const refFrame = await captureReferenceDepth();
    if (!refFrame) return;
    frozen = refFrame;
    point = undefined;
    const { w, h } = frozen;
    referenceCanvas.width = frozenColor.width = w;
    referenceCanvas.height = frozenColor.height = h;
    frozenColor.getContext("2d").drawImage(acceptedColor, 0, 0, w, h);
    referenceContext.drawImage(frozenColor, 0, 0);
    $("#range").value = "";
    $("#reference-panel").hidden = false;
  } catch (error) {
    $("#scale-status").textContent = error.message;
  }
};

referenceCanvas.onclick = (event) => {
  if (!frozen) return;
  const rect = referenceCanvas.getBoundingClientRect();
  const x = Math.floor(((event.clientX - rect.left) * frozen.w) / rect.width);
  const y = Math.floor(((event.clientY - rect.top) * frozen.h) / rect.height);
  point = { x, y };
  referenceContext.drawImage(frozenColor, 0, 0);
  referenceContext.strokeStyle = "#b9f7a0";
  referenceContext.strokeRect(x - 3.5, y - 3.5, 7, 7);
};

$("#add-reference").onclick = () => {
  try {
    if (!point || !frozen) throw Error("Select the measured point on the frozen frame.");
    if (references.length >= maxReferences)
      throw Error("Nine references are already set. Reset to recalibrate.");
    references.push(referenceAt(frozen.cm, frozen.w, frozen.h, point.x, point.y, $("#range").valueAsNumber));
    scale = fitScale(references, hfov);
    calibrationRev += 1;
    syncTracker.setCalibrationRev(calibrationRev);
    worldNeedsReset = true;
    invalidateOverlays("calibration");
    discardReference();
    showCalibration();
    renderLatest();
  } catch (error) {
    $("#scale-status").textContent = error.message;
  }
};

$("#reset-reference").onclick = () => {
  resetCalibration();
  worldNeedsReset = true;
  renderLatest();
};

let scene;
try {
  scene = createScene(stage, {
    onOrbitChange(deg) {
      $("#orbit").value = String(deg);
    },
    onViewChange(_nextViewRev, reason) {
      syncTracker.bumpViewRev();
      invalidateOverlays(`view_${reason}`);
    },
  });
} catch (error) {
  $("#empty").textContent = "WebGL 2 is unavailable in this browser";
  status.textContent = error.message;
  throw error;
}
window.__liveScene = scene;

let generation = 0,
  pending = false,
  callback = 0,
  running = false,
  objectURL;
let intervalStart = 0,
  updates = 0,
  view = "chase",
  active = false;

function cancelScheduled() {
  if (callback) video.cancelVideoFrameCallback(callback);
  callback = 0;
  intervalStart = 0;
}

function stop({ keepalive = false, skipRelease = false } = {}) {
  generation++;
  running = active = false;
  worldNeedsReset = true;
  lastPresentedFrames = null;
  cancelScheduled();
  abortPendingRequests("stop");
  video.pause();
  video.srcObject?.getTracks().forEach((track) => track.stop());
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = undefined;
  $("#pause").disabled = $("#stop").disabled = true;
  $("#reset-world").disabled = true;
  appliedBevDiffSeq = 0;
  closeDiffusionView();
  $("#rollout").value = "0";
  $("#rollout-val").textContent = "+0.0s";
  scene.setRollout(0);
  $("#pause").textContent = "Pause";
  $("#time").textContent = "";
  $("#source").textContent = "No source selected";
  $("#empty").hidden = false;
  showTelemetry(null);
  updateDiffusionControls();
  scene.setPaused(true);
  scene.clear();
  clearBufferedPresentation();
  clearTransientBuffers();
  latest = undefined;
  $("#freeze-reference").disabled = $("#hfov").disabled = true;
  resetCalibration();
  if (!skipRelease) releaseWorldSession({ keepalive });
}

function fail(error) {
  stop();
  status.textContent = error.message || String(error);
}

function schedule() {
  if (
    active &&
    running &&
    !pending &&
    !callback &&
    !document.hidden &&
    !video.ended &&
    syncTracker.snapshot().state !== "unavailable"
  ) {
    callback = video.requestVideoFrameCallback((_, frame) => {
      callback = 0;
      processFrame(frame.mediaTime, frame);
    });
  }
}

async function processFrame(time, frameMeta = null) {
  const current = generation;
  pending = true;
  const callbackMs = performance.now();
  const videoAtCallback = video.currentTime;
  const sourceFrameId = nextSourceFrameId++;
  syncTracker.recordSourceCallback();
  if (frameMeta && typeof frameMeta.presentedFrames === "number") {
    if (lastPresentedFrames !== null && frameMeta.presentedFrames > lastPresentedFrames + 1) {
      const skipped = frameMeta.presentedFrames - lastPresentedFrames - 1;
      syncTracker.recordSkippedInput(skipped);
    }
    lastPresentedFrames = frameMeta.presentedFrames;
  }

  let controller = null;
  let timer = 0;
  try {
    const ratio = video.videoWidth / video.videoHeight;
    if (!(ratio >= 0.25 && ratio <= 4))
      throw Error("Choose a video with an aspect ratio between 1:4 and 4:1.");
    const scaleDown = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.round(video.videoWidth * scaleDown),
      h = Math.round(video.videoHeight * scaleDown);
    if (color.width !== w || color.height !== h) {
      color.width = w;
      color.height = h;
    }
    colorContext.drawImage(video, 0, 0, w, h);
    // Freeze high-resolution source color dedicated to this exact in-flight frame until publication or cancellation.
    if (inFlightColor.width !== w || inFlightColor.height !== h) {
      inFlightColor.width = w;
      inFlightColor.height = h;
    }
    inFlightContext.drawImage(color, 0, 0, w, h);

    const factor = Math.min(1, 384 / Math.max(w, h));
    const dw = Math.round(w * factor),
      dh = Math.round(h * factor);
    if (small.width !== dw || small.height !== dh) {
      small.width = dw;
      small.height = dh;
    }
    smallContext.drawImage(inFlightColor, 0, 0, dw, dh);
    const jpeg = await new Promise((resolve) => small.toBlob(resolve, "image/jpeg", 0.9));
    const encodeDoneMs = performance.now();
    if (current !== generation || document.hidden) {
      syncTracker.recordSkippedInput(1);
      return;
    }

    if (isWorldMode()) {
      if (!activeSessionId) {
        const claimed = await claimWorldSession(activeSourceId, activeCameraId);
        if (!claimed || current !== generation || document.hidden) return;
      }
      const syncSnap = syncTracker.snapshot();
      const resetFlag = worldNeedsReset || syncSnap.appliedGeneration === null;
      const wantBevDiff =
        timingMode === "live" &&
        $("#style").value === "world" &&
        Boolean($("#diffusion-bev")?.checked) &&
        Boolean(diffusionInfo.loaded);
      const safeMediaTime = Math.max(0, time);
      const requestedTargetTime = timingMode === "buffered" ? Math.max(0, safeMediaTime - 0.5) : safeMediaTime;
      const query = new URLSearchParams({
        hfov: String(hfov),
        scale: String(scale),
        time: String(safeMediaTime),
        target_time: String(requestedTargetTime),
        reset: String(resetFlag),
        diffuse_bev: String(wantBevDiff),
        session_id: activeSessionId,
        source_id: activeSourceId,
        source_frame_id: String(sourceFrameId),
        camera_id: activeCameraId,
        calibration_rev: String(calibrationRev),
        bundle: "true",
      });
      if (!resetFlag && syncSnap.appliedGeneration !== null && syncSnap.appliedSeq !== null) {
        query.set("expected_generation", String(syncSnap.appliedGeneration));
        query.set("expected_seq", String(syncSnap.appliedSeq));
      }
      const reqStamp = {
        sessionId: activeSessionId,
        sourceId: activeSourceId,
        sourceFrameId,
        calibrationRev,
      };
      controller = new AbortController();
      frameAbort = controller;
      timer = setTimeout(() => controller.abort("timeout"), 30000);
      const requestSentMs = performance.now();
      const response = await fetch("/world/frame?" + query.toString(), {
        method: "POST",
        headers: {
          "Content-Type": "image/jpeg",
          "X-World-Session": activeSessionId,
        },
        body: jpeg,
        signal: controller.signal,
      });
      const headersMs = performance.now();
      if (current !== generation || document.hidden || controller.signal.aborted) {
        syncTracker.recordSkippedInput(1);
        return;
      }
      if (response.status === 429) {
        traceMeta.http429++;
        syncTracker.recordSkippedInput(1);
        recordTraceEvent("input_dropped_busy", { sourceFrameId, mediaTimeS: safeMediaTime });
        status.textContent = "Waiting for the GPU";
        return;
      }
      if (response.status === 409) {
        traceMeta.http409++;
        const err = await response.json().catch(() => ({}));
        const detail = err.detail || "Live world session conflict.";
        if (/owns the live world|expired|released|Unknown world session/i.test(detail)) {
          activeSessionId = null;
          syncTracker.markUnavailable(detail);
          recordTraceEvent("session_lost", { sourceFrameId, detail });
          status.textContent = detail;
          return;
        }
        syncTracker.markRecovering(detail);
        worldNeedsReset = true;
        recordTraceEvent("predecessor_resync", { sourceFrameId, detail });
        status.textContent = "Resyncing live 4D world…";
        return;
      }
      if (!response.ok)
        throw Error((await response.json().catch(() => ({}))).detail || "Live world request failed.");
      const rawHeader = response.headers.get("X-World");
      if (!rawHeader) throw Error("Missing live-world metadata.");
      const format = response.headers.get("X-World-Format") || "DCW3";
      const meta = JSON.parse(rawHeader);
      const bevDiffSeq = Number(response.headers.get("X-Diffusion-Bev-Seq") || "0");
      const bytes = await response.arrayBuffer();
      const bodyMs = performance.now();
      if (current !== generation || document.hidden || controller.signal.aborted) {
        syncTracker.recordSkippedInput(1);
        return;
      }

      const verdict = syncTracker.evaluateFrameReply(meta, reqStamp);
      if (!verdict.ok) {
        recordTraceEvent("frame_reply_rejected", {
          reason: verdict.reason,
          requireReset: verdict.requireReset,
          metaGen: meta.generation,
          metaSeq: meta.seq,
          metaBaseSeq: meta.base_seq,
          sourceFrameId,
        });
        if (verdict.requireReset) {
          syncTracker.markRecovering(verdict.reason);
          worldNeedsReset = true;
          status.textContent = "Resyncing live 4D world…";
        }
        return;
      }

      let delta;
      let meshCm = null;
      try {
        if (format === "DCW3") {
          const packet = unpackWorldFramePacket(bytes, meta);
          delta = packet.delta;
          meshCm = packet.meshCm;
        } else {
          delta = unpackWorldDelta(bytes);
        }
      } catch (packetError) {
        syncTracker.markRecovering(packetError.message || "malformed_packet");
        worldNeedsReset = true;
        recordTraceEvent("packet_rejected", { reason: packetError.message, sourceFrameId });
        status.textContent = "Malformed world packet · resyncing…";
        return;
      }

      if (acceptedColor.width !== w || acceptedColor.height !== h) {
        acceptedColor.width = w;
        acceptedColor.height = h;
      }
      acceptedContext.drawImage(inFlightColor, 0, 0, w, h);

      worldNeedsReset = false;
      latest = undefined;
      if (meta.reset) {
        appliedBevDiffSeq = 0;
        bufferedTimeline.clear();
        invalidateOverlays(`world_reset_${meta.reset_reason}`);
      }

      let displayedMeta = meta;
      let displayTargetTimeS = meta.media_time_s;
      let displayedAgeMs = Number((Math.max(0, video.currentTime - meta.media_time_s) * 1000).toFixed(2));
      let bufferedFillCount = 0;
      let deadlineMissed = false;
      let droppedOptional = false;

      if (meshCm && timingMode === "buffered") {
        const snapColor = snapshotBufferedColor(acceptedColor);
        bufferedTimeline.push({
          generation: meta.generation,
          seq: meta.seq,
          mediaTimeS: meta.media_time_s,
          receivedMs: bodyMs,
          meta,
          meshMeta: meta.mesh,
          delta,
          meshCm,
          colorCanvas: snapColor.canvas,
          ego: meta.ego,
          actors: meta.actors,
          // Delta and mesh normally share the same immutable DCW3 packet.
          byteSize: snapColor.bytes + bytes.byteLength + (meshCm.buffer === bytes ? 0 : meshCm.byteLength),
        });
        // Present the actual primary time, including when the ideal playhead falls between frames.
        const plan = bufferedTimeline.select(performance.now(), video.currentTime, "buffered", false);
        if (plan) {
          displayTargetTimeS = plan.targetTimeS;
          displayedAgeMs = plan.actualDelayMs;
          bufferedFillCount = plan.fillEntries.length;
          deadlineMissed = plan.deadlineMissed;
          droppedOptional = plan.droppedOptional;
          if (!presentPlan(plan)) return;
          displayedMeta = plan.primary.meta;
          if (pipBuffered && pipBufferedCtx) {
            const pc = plan.primary.colorCanvas;
            if (pipBuffered.width !== pc.width || pipBuffered.height !== pc.height) {
              pipBuffered.width = pc.width;
              pipBuffered.height = pc.height;
            }
            pipBufferedCtx.drawImage(pc, 0, 0);
            pipBuffered.hidden = false;
          }
          updateDelayPill(plan);
          syncBufferedAudio(plan.targetTimeS);
        } else {
          scene.updateWorldFrame(meta, delta, meshCm, acceptedColor);
        }
      } else if (meshCm) {
        lastPublishedDelayMs = displayedAgeMs;
        lastDisplayedTimeS = meta.media_time_s;
        if (pipBuffered) pipBuffered.hidden = true;
        updateDelayPill(null);
        scene.updateWorldFrame(meta, delta, meshCm, acceptedColor);
      } else {
        scene.updateWorld(meta, delta);
      }
      syncTracker.commitFrame(meta);
      showTelemetry(displayedMeta);
      const appliedMs = performance.now();
      const videoAtApply = video.currentTime;
      const histStats = scene.getHistoryStats();
      const camReport = scene.getCameraReport();

      const sampleRecord = {
        sessionId: meta.session_id,
        generation: meta.generation,
        seq: meta.seq,
        baseSeq: meta.base_seq,
        sourceId: meta.source_id,
        sourceFrameId: meta.source_frame_id,
        displayedSeq: displayedMeta.seq,
        displayedSourceFrameId: displayedMeta.source_frame_id,
        displayedSceneType: displayedMeta.ego.scene_type ?? null,
        calibrationRev: meta.calibration_rev,
        timingMode,
        sceneType: meta.ego.scene_type ?? "street",
        trackingOk: meta.ego.tracking_ok ?? true,
        poseQuality: meta.ego.pose_quality ?? 1,
        reprojErrorPx: meta.ego.reproj_error_px ?? 0,
        mapFrozen: Boolean(meta.stats.map_frozen),
        residualMotionPixels: meta.stats.residual_motion_pixels ?? 0,
        reset: meta.reset,
        resetReason: meta.reset_reason,
        motionState: meta.ego.motion_state,
        mediaTimeS: meta.media_time_s,
        targetTimeS: Number(displayTargetTimeS.toFixed(4)),
        videoAtCallback: Number(videoAtCallback.toFixed(4)),
        videoAtApply: Number(videoAtApply.toFixed(4)),
        videoAtRaf: null,
        callbackMs: Number(callbackMs.toFixed(2)),
        encodeDoneMs: Number(encodeDoneMs.toFixed(2)),
        requestSentMs: Number(requestSentMs.toFixed(2)),
        headersMs: Number(headersMs.toFixed(2)),
        bodyMs: Number(bodyMs.toFixed(2)),
        appliedMs: Number(appliedMs.toFixed(2)),
        rafMs: null,
        callbackToAppliedMs: Number((appliedMs - callbackMs).toFixed(2)),
        sourceAgeAtApplyMs: Number((Math.max(0, videoAtApply - meta.media_time_s) * 1000).toFixed(2)),
        displayedAgeAtApplyMs: Number((Math.max(0, videoAtApply - displayTargetTimeS) * 1000).toFixed(2)),
        sourceAgeAtRafMs: null,
        bufferedFillCount,
        deadlineMissed,
        droppedOptional,
        historySlotsActive: histStats.activeHistorySlots,
        historyRendered: histStats.activeRenderedHistory,
        historyBytes: histStats.totalBytes,
        historyCarved: histStats.lastCarvedVertices,
        coverageFraction: histStats.coverageFraction,
        stretchFraction: histStats.stretchFraction,
        cameraRequestedHeightM: camReport.requestedHeightM,
        cameraAchievedHeightM: camReport.achievedHeightM,
        cameraOffsetOrigin: camReport.offsetOrigin,
        cameraEgoBackM: camReport.egoBackM,
        cameraEgoRiseM: camReport.egoRiseM,
        cameraEgoRightM: camReport.egoRightM,
        packetFormat: format,
        packetBytes: bytes.byteLength,
        meshBytes: displayedMeta.mesh.byte_length,
        meshGeneration: displayedMeta.generation,
        meshSeq: displayedMeta.seq,
        inferenceMs: meta.stats.inference_ms,
        stagesMs: {
          depth: meta.stats.depth_ms,
          detect: meta.stats.detect_ms,
          odometry: meta.stats.odometry_ms,
          integrate: meta.stats.integrate_ms,
          track: meta.stats.track_ms,
          mesh: meta.stats.mesh_ms,
          pack: meta.stats.pack_ms,
        },
      };
      if (traceMeta.firstCallbackToAppliedMs === null) {
        traceMeta.firstCallbackToAppliedMs = sampleRecord.callbackToAppliedMs;
      }
      pushBounded(traceSamples, sampleRecord, MAX_TRACE_SAMPLES);
      if (meta.reset || meta.seq <= 1) {
        pushBounded(
          cutTraces,
          {
            generation: meta.generation,
            seq: meta.seq,
            resetReason: meta.reset_reason,
            motionState: meta.ego.motion_state,
            mediaTimeS: meta.media_time_s,
            inferenceMs: meta.stats.inference_ms,
            callbackToAppliedMs: sampleRecord.callbackToAppliedMs,
            stagesMs: sampleRecord.stagesMs,
          },
          200,
        );
      }
      requestAnimationFrame(() => {
        sampleRecord.rafMs = Number(performance.now().toFixed(2));
        sampleRecord.videoAtRaf = Number(video.currentTime.toFixed(4));
        sampleRecord.sourceAgeAtRafMs = Number((Math.max(0, video.currentTime - meta.media_time_s) * 1000).toFixed(2));
      });

      if ($("#style").value === "world" && bevDiffSeq > appliedBevDiffSeq && !fetchingBevDiff) {
        fetchBevDiffusion();
      }
    } else {
      const traffic = $("#traffic").checked || $("#style").value === "traffic";
      const response = await fetch("/depth?traffic=" + traffic, {
        method: "POST",
        headers: { "Content-Type": "image/jpeg" },
        body: jpeg,
        signal: AbortSignal.timeout(30000),
      });
      if (current !== generation || document.hidden) return;
      if (response.status === 429) {
        traceMeta.http429++;
        status.textContent = "Waiting for the GPU";
        return;
      }
      if (!response.ok)
        throw Error((await response.json().catch(() => ({}))).detail || "Depth request failed.");
      const bytes = await response.arrayBuffer();
      if (current !== generation || document.hidden) return;
      if (bytes.byteLength !== dw * dh * 2) throw Error("Incomplete depth frame.");
      const objects = traffic ? JSON.parse(response.headers.get("X-Detections")) : [];
      if (!Array.isArray(objects) || objects.length > 16) throw Error("Invalid traffic data.");
      if (latest && (latest.w !== dw || latest.h !== dh)) resetCalibration();
      if (acceptedColor.width !== w || acceptedColor.height !== h) {
        acceptedColor.width = w;
        acceptedColor.height = h;
      }
      acceptedContext.drawImage(inFlightColor, 0, 0, w, h);
      latest = { cm: new Uint16Array(bytes), w: dw, h: dh, objects };
      renderLatest();
      showTelemetry(null);
    }

    $("#freeze-reference").disabled = $("#hfov").disabled = false;
    $("#reset-world").disabled = !isWorldMode();
    updateDiffusionControls();
    $("#empty").hidden = true;
    const shownT = isWorldMode() && timingMode === "buffered" ? lastDisplayedTimeS : time;
    $("#time").textContent = shownT.toFixed(2) + " s";
    const now = performance.now();
    if (!intervalStart) {
      intervalStart = now;
      updates = 0;
      status.textContent = isWorldMode() ? "Updating live 4D world" : "Receiving depth frames";
    } else {
      updates++;
      if (now - intervalStart >= 1000) {
        const hz = ((updates * 1000) / (now - intervalStart)).toFixed(1);
        status.textContent = hz + (isWorldMode() ? " world updates/s" : " depth updates/s");
        updates = 0;
        intervalStart = now;
      }
    }
  } catch (error) {
    if (error?.name === "AbortError") {
      syncTracker.recordSkippedInput(1);
      recordTraceEvent("request_aborted", { sourceFrameId });
      return;
    }
    if (current === generation) fail(error);
  } finally {
    clearTimeout(timer);
    if (frameAbort === controller) frameAbort = null;
    pending = false;
    schedule();
  }
}

async function resume() {
  const current = generation;
  running = true;
  scene.setPaused(false);
  try {
    const wasEnded = video.ended;
    if (wasEnded) {
      video.currentTime = 0;
      worldNeedsReset = true;
      lastPresentedFrames = null;
    }
    if (isWorldMode() && (!activeSessionId || wasEnded)) {
      const claimed = await claimWorldSession(activeSourceId, activeCameraId);
      if (!claimed || current !== generation) return;
    }
    video.srcObject?.getVideoTracks().forEach((track) => {
      track.enabled = true;
    });
    await video.play();
    if (current !== generation || document.hidden) return;
    $("#pause").textContent = "Pause";
    status.textContent = isWorldMode() ? "Initializing live 4D world… (showing source video)" : "Estimating depth…";
    schedule();
  } catch (error) {
    if (current === generation) fail(error);
  }
}

async function start(source, label, cameraId = "file") {
  stop({ skipRelease: isWorldMode() });
  const sourceId = source instanceof File ? source.name : source instanceof MediaStream ? `camera:${cameraId}` : String(source);
  activeSourceId = sourceId;
  activeCameraId = cameraId;
  nextSourceFrameId = 0;
  lastPresentedFrames = null;
  if (source instanceof File) {
    objectURL = URL.createObjectURL(source);
    video.src = objectURL;
  } else if (source instanceof MediaStream) {
    video.srcObject = source;
    source.getVideoTracks()[0].onended = () => {
      if (video.srcObject === source) fail(Error("Camera disconnected."));
    };
  } else video.src = source;
  $("#source").textContent = label;
  $("#pause").disabled = $("#stop").disabled = false;
  active = true;
  worldNeedsReset = true;
  if (isWorldMode()) {
    const claimed = await claimWorldSession(sourceId, cameraId);
    if (!claimed) {
      // Keep source video playable/visible during explicit unavailable conflict without advancing server state.
      await video.play().catch(() => {});
      return;
    }
  }
  await resume();
}

$("#example").onclick = () => start("/sample", "Example recording", "sample");
$("#file").onchange = (event) => {
  const file = event.target.files[0];
  if (file) start(file, file.name, "file");
  event.target.value = "";
};

$("#pause").onclick = () => {
  if (!running) {
    resume();
    return;
  }
  running = false;
  generation++;
  cancelScheduled();
  abortPendingRequests("pause");
  invalidateOverlays("pause");
  if (bufferedAudio && !bufferedAudio.paused) bufferedAudio.pause();
  clearTransientBuffers();
  video.pause();
  video.srcObject?.getVideoTracks().forEach((track) => {
    track.enabled = false;
  });
  scene.setPaused(true);
  $("#pause").textContent = "Resume";
  status.textContent = "Paused";
};

$("#stop").onclick = () => {
  stop();
  status.textContent = "Stopped";
};

$("#reset-world").onclick = () => {
  if (!activeSessionId) return;
  generation++;
  abortPendingRequests("manual_reset");
  worldNeedsReset = true;
  appliedBevDiffSeq = 0;
  clearBufferedPresentation();
  invalidateOverlays("manual_reset");
  scene.clearWorld();
  showTelemetry(null);
  fetch("/world/reset?session_id=" + encodeURIComponent(activeSessionId), {
    method: "POST",
    headers: { "X-World-Session": activeSessionId },
  }).catch(() => {});
  recordTraceEvent("manual_reset", { sessionId: activeSessionId });
  status.textContent = "World memory cleared";
};

video.addEventListener("seeking", () => {
  if (!active) return;
  generation++;
  lastPresentedFrames = null;
  worldNeedsReset = true;
  clearBufferedPresentation();
  abortPendingRequests("seek");
  invalidateOverlays("seek");
  recordTraceEvent("seek", { mediaTimeS: Number(video.currentTime.toFixed(4)) });
});

video.addEventListener("seeked", () => {
  if (active && running) schedule();
});

video.onended = () => {
  running = false;
  generation++;
  cancelScheduled();
  abortPendingRequests("ended");
  scene.setPaused(true);
  $("#pause").textContent = "Replay";
  status.textContent = "Recording ended";
};

video.onerror = () => {
  if (active) fail(Error(video.error?.message || "This video could not be decoded."));
};

$("#devices").onclick = async () => {
  const current = generation;
  try {
    const permission = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    permission.getTracks().forEach((track) => track.stop());
    const inputs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    if (current !== generation) return;
    if (!inputs.length) throw Error("Windows reports no camera devices.");
    camera.replaceChildren(...inputs.map((d, i) => new Option(d.label || "Camera " + (i + 1), d.deviceId)));
    const phone = inputs.find((d) => /camo|iphone/i.test(d.label));
    if (phone) camera.value = phone.deviceId;
    $("#picker").hidden = false;
  } catch (error) {
    status.textContent = "Camera selection failed · " + error.message;
  }
};

$("#cancel").onclick = () => {
  $("#picker").hidden = true;
};

$("#connect").onclick = async () => {
  const current = generation;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { deviceId: { exact: camera.value }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    if (current !== generation || $("#picker").hidden) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    $("#picker").hidden = true;
    await start(stream, camera.selectedOptions[0].text, camera.value || "camera");
  } catch (error) {
    status.textContent = "Camera could not start · " + error.message;
  }
};

function setView(name, resetGesture = false) {
  view = name;
  document
    .querySelectorAll("[data-view]")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.view === view));
  $("#orbit").disabled = name === "driver";
  if (resetGesture && name !== "driver") {
    $("#orbit").value = "0";
  }
  scene.setView(view, Number($("#orbit").value), resetGesture);
}

function setTimingMode(nextMode) {
  const mode = nextMode === "buffered" ? "buffered" : "live";
  if (mode === timingMode) return;
  timingMode = mode;
  document
    .querySelectorAll("[data-timing]")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.timing === timingMode));
  invalidateOverlays("timing_mode_changed");
  if (timingMode === "live") {
    const latest = bufferedTimeline.select(performance.now(), video.currentTime, "live");
    if (latest && presentPlan(latest)) showTelemetry(latest.primary.meta);
    clearBufferedPresentation();
  } else {
    scene.clearDiffusionBev();
    appliedBevDiffSeq = 0;
  }
  updateDiffusionControls();
  recordTraceEvent("timing_mode_changed", { timingMode });
  updateFidelityNote();
}

document.querySelectorAll("[data-timing]").forEach((b) => {
  b.onclick = () => setTimingMode(b.dataset.timing);
});
if ($("#delay-pill")) {
  $("#delay-pill").onclick = () => setTimingMode("live");
}
if ($("#history-slots")) {
  $("#history-slots").onchange = () => {
    const n = Number($("#history-slots").value) || 5;
    scene.setHistorySlots(n);
    recordTraceEvent("history_slots_changed", { slots: n });
  };
}
if ($("#inspect-layer")) {
  $("#inspect-layer").onchange = () => {
    const layer = $("#inspect-layer").value || "composite";
    scene.setInspectLayer(layer);
    recordTraceEvent("inspect_layer_changed", { layer });
  };
}
if ($("#adaptive-camera")) {
  $("#adaptive-camera").onchange = () => {
    const adaptive = Boolean($("#adaptive-camera").checked);
    scene.setCameraPolicy({ fixedMode: !adaptive });
    recordTraceEvent("camera_policy_changed", { fixedMode: !adaptive });
  };
}

document.querySelectorAll("[data-view]").forEach((b) => {
  b.onclick = () => setView(b.dataset.view, true);
});
$("#orbit").oninput = () => setView(view, false);
$("#traffic").onchange = () => scene.setLabels($("#traffic").checked);
$("#paths").onchange = () => scene.setPaths($("#paths").checked);
$("#diffusion-bev").onchange = () => {
  const on = $("#diffusion-bev").checked;
  scene.setShowDiffusionBev(on);
  updateFidelityNote();
  if (
    on &&
    active &&
    activeSessionId &&
    $("#style").value === "world" &&
    diffusionInfo.available &&
    appliedBevDiffSeq === 0
  ) {
    fetch("/world/diffusion/bev?session_id=" + encodeURIComponent(activeSessionId), {
      method: "POST",
      headers: { "X-World-Session": activeSessionId },
    })
      .then(() => pollDiffusionStatus())
      .catch(() => {});
  }
};
$("#diffuse-view").onclick = () => runDiffuseView();
$("#diffusion-close").onclick = () => closeDiffusionView();
$("#diffusion-opacity").oninput = () => {
  $("#diffusion-img").style.opacity = $("#diffusion-opacity").value;
};
$("#rollout").oninput = () => {
  const s = Number($("#rollout").value);
  $("#rollout-val").textContent = `+${s.toFixed(1)}s`;
  scene.setRollout(s);
};
$("#style").onchange = () => {
  const mode = $("#style").value;
  scene.setMode(mode);
  const worldActive = mode === "world" || mode === "world-observed";
  $("#paths").disabled = $("#rollout").disabled = !worldActive;
  if (mode !== "world") closeDiffusionView();
  if (worldActive) {
    worldNeedsReset = true;
    appliedBevDiffSeq = 0;
    $("#reset-world").disabled = !active;
  } else {
    showTelemetry(null);
    $("#reset-world").disabled = true;
    renderLatest();
  }
  updateDiffusionControls();
  updateFidelityNote();
};

scene.setMode($("#style").value);
scene.setLabels($("#traffic").checked);
scene.setShowDiffusionBev($("#diffusion-bev").checked);
if ($("#history-slots")) scene.setHistorySlots(Number($("#history-slots").value) || 5);
if ($("#inspect-layer")) scene.setInspectLayer($("#inspect-layer").value || "composite");
if ($("#adaptive-camera")) scene.setCameraPolicy({ fixedMode: !$("#adaptive-camera").checked });
updateDiffusionControls();
updateFidelityNote();
pollDiffusionStatus();

window.__liveDiffusion = {
  getStatus: () => diffusionInfo,
  diffuseView: runDiffuseView,
  triggerBev: async (steps = 6) => {
    if (!activeSessionId || timingMode !== "live") return false;
    const r = await fetch(`/world/diffusion/bev?steps=${steps}&session_id=${encodeURIComponent(activeSessionId)}`, {
      method: "POST",
      headers: { "X-World-Session": activeSessionId },
    });
    if (r.ok) pollDiffusionStatus();
    return r.ok;
  },
  fetchBev: fetchBevDiffusion,
  closeOverlay: closeDiffusionView,
};

window.__liveTrace = {
  getSummary: () => ({
    clientId,
    timingMode,
    lastPublishedDelayMs,
    generatedCompletions,
    sync: syncTracker.snapshot(),
    render: scene.getRenderStats(),
    history: scene.getHistoryStats(),
    timeline: bufferedTimeline.getStats(),
    camera: scene.getCameraReport(),
    sceneType: scene.getSceneType(),
    meta: { ...traceMeta },
    sampleCount: traceSamples.length,
    eventCount: traceEvents.length,
    cutTraces: cutTraces.slice(),
  }),
  setTimingMode,
  getSamples: () => traceSamples.slice(),
  getEvents: () => traceEvents.slice(),
  reset: () => {
    traceSamples.length = 0;
    traceEvents.length = 0;
    cutTraces.length = 0;
    generatedCompletions = 0;
    scene.resetRenderStats?.();
    traceMeta = {
      sessionClaimMs: traceMeta.sessionClaimMs,
      firstCallbackToAppliedMs: null,
      serverWarmup: traceMeta.serverWarmup,
      http429: 0,
      http409: 0,
    };
  },
};

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    generation++;
    cancelScheduled();
    abortPendingRequests("hidden");
    invalidateOverlays("hidden");
    if (bufferedAudio && !bufferedAudio.paused) bufferedAudio.pause();
    clearTransientBuffers();
    if (statusTimer) {
      clearTimeout(statusTimer);
      statusTimer = 0;
    }
    video.pause();
    video.srcObject?.getVideoTracks().forEach((track) => {
      track.enabled = false;
    });
    scene.setPaused(true);
  } else {
    pollDiffusionStatus();
    if (active && running) resume();
    else scene.draw();
  }
});

window.addEventListener("pagehide", (e) => {
  if (!e.persisted) {
    if (statusTimer) {
      clearTimeout(statusTimer);
      statusTimer = 0;
    }
    stop({ keepalive: true });
    scene.dispose();
  }
});

fetch("/sample", { method: "HEAD" })
  .then((r) => {
    $("#example").hidden = !r.ok;
    if (r.ok && new URLSearchParams(location.search).has("example") && !active) $("#example").click();
  })
  .catch(() => {});
