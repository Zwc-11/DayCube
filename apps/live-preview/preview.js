import { createScene } from "./scene.js";
import { defaultFov, fitScale, maxReferences, referenceAt } from "./calibration.js";
import { unpackWorldDelta } from "./world-protocol.js";

const $ = (selector) => document.querySelector(selector);
const video = $("video"),
  status = $("#status"),
  camera = $("#camera"),
  stage = $("#stage");
const color = document.createElement("canvas"),
  small = document.createElement("canvas");
const colorContext = color.getContext("2d", { alpha: false });
const smallContext = small.getContext("2d", { alpha: false });
const acceptedColor = document.createElement("canvas");
const acceptedContext = acceptedColor.getContext("2d", { alpha: false });
const referenceCanvas = $("#reference-image");
const referenceContext = referenceCanvas.getContext("2d", { alpha: false });
const frozenColor = document.createElement("canvas");

let latest,
  frozen,
  point,
  measuredFov = false,
  hfov = defaultFov,
  scale = 1,
  worldNeedsReset = true,
  diffusionInfo = { available: false, loaded: false, loading: false, model: null, reason: null },
  appliedBevDiffSeq = 0,
  fetchingBevDiff = false,
  diffViewBusy = false,
  diffViewUrl = null,
  statusTimer = 0;
const references = [];

function isWorldMode() {
  const mode = $("#style").value;
  return mode === "world" || mode === "world-observed";
}

function updateFidelityNote() {
  const mode = $("#style").value;
  if (mode === "world") {
    const diffOn = $("#diffusion-bev")?.checked && diffusionInfo.loaded;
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
  if (chk) chk.disabled = !worldFull || !diffusionInfo.available;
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
    legend.textContent = "Finetuned DAV2-LoRA depth";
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
  if (fetchingBevDiff) return;
  fetchingBevDiff = true;
  const current = generation;
  try {
    const res = await fetch("/world/diffusion/bev", { signal: AbortSignal.timeout(15000) });
    if (current !== generation || res.status === 204 || !res.ok) return;
    const rawMeta = res.headers.get("X-Diffusion");
    const seq = Number(res.headers.get("X-Diffusion-Seq") || "0");
    if (!rawMeta) return;
    const meta = JSON.parse(rawMeta);
    const bytes = new Uint8Array(await res.arrayBuffer());
    if (current !== generation) return;
    appliedBevDiffSeq = Math.max(appliedBevDiffSeq, seq);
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
      updateDiffusionControls();
      updateFidelityNote();
      if (
        active &&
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
  if (!active || !isWorldMode() || diffViewBusy || !diffusionInfo.available) return;
  diffViewBusy = true;
  updateDiffusionControls();
  const prevStatus = status.textContent;
  status.textContent = "Wan2.1-VACE diffusing novel view…";
  try {
    const pair = await scene.captureObservedPair(512, 320);
    if (!pair || !pair.sceneBlob || !pair.maskBlob) throw Error("No 3D world frame available to diffuse.");
    const refBlob =
      small.width > 0 && small.height > 0
        ? await new Promise((resolve) => small.toBlob(resolve, "image/jpeg", 0.9))
        : null;
    const sceneBuf = new Uint8Array(await pair.sceneBlob.arrayBuffer());
    const maskBuf = new Uint8Array(await pair.maskBlob.arrayBuffer());
    const refBuf = refBlob ? new Uint8Array(await refBlob.arrayBuffer()) : new Uint8Array(0);
    const packed = new Uint8Array(12 + sceneBuf.byteLength + maskBuf.byteLength + refBuf.byteLength);
    const dv = new DataView(packed.buffer);
    dv.setUint32(0, sceneBuf.byteLength, true);
    dv.setUint32(4, maskBuf.byteLength, true);
    dv.setUint32(8, refBuf.byteLength, true);
    packed.set(sceneBuf, 12);
    packed.set(maskBuf, 12 + sceneBuf.byteLength);
    if (refBuf.byteLength) packed.set(refBuf, 12 + sceneBuf.byteLength + maskBuf.byteLength);

    const rolloutVal = Number($("#rollout").value) || 0;
    const query = new URLSearchParams({
      width: "512",
      height: "320",
      steps: "8",
      guidance: "4.5",
      rollout_s: rolloutVal.toFixed(1),
    });
    const res = await fetch("/world/diffusion/view?" + query.toString(), {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: packed,
      signal: AbortSignal.timeout(120000),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw Error(err.detail || "Diffusion view request failed.");
    }
    const meta = JSON.parse(res.headers.get("X-Diffusion") || "{}");
    const jpg = await res.blob();
    closeDiffusionView();
    diffViewUrl = URL.createObjectURL(jpg);
    $("#diffusion-img").src = diffViewUrl;
    $("#diffusion-img").style.opacity = $("#diffusion-opacity").value;
    const pct = Math.round((meta.imagined_share ?? 0) * 100);
    const rolloutTag = (meta.rollout_s ?? 0) > 0 ? ` · +${meta.rollout_s.toFixed(1)}s rollout` : "";
    const secs = ((meta.inference_ms ?? 0) / 1000).toFixed(1);
    $("#diffusion-badge").textContent = `Wan2.1-VACE · Imagined ${pct}%${rolloutTag} · ${secs}s`;
    $("#diffusion-overlay").hidden = false;
    diffusionInfo.loaded = true;
    diffusionInfo.last_imagined_share = meta.imagined_share;
    status.textContent = `Diffused view ready (${secs}s · ${pct}% imagined)`;
    return meta;
  } catch (error) {
    status.textContent = error.message || String(error);
    return null;
  } finally {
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
  el.textContent =
    `${roadM2} m² road · ${stats.active_surfels.toLocaleString()} 3D surfels · ` +
    `${stats.total_carved.toLocaleString()} carved · ${actors.length} tracked${riskTag} · ${motion}`;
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
    worldNeedsReset = true;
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
    worldNeedsReset = true;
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

function stop() {
  generation++;
  running = active = false;
  worldNeedsReset = true;
  cancelScheduled();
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
  latest = undefined;
  $("#freeze-reference").disabled = $("#hfov").disabled = true;
  resetCalibration();
  fetch("/world/reset", { method: "POST" }).catch(() => {});
}

function fail(error) {
  stop();
  status.textContent = error.message || String(error);
}

function schedule() {
  if (active && running && !pending && !callback && !document.hidden && !video.ended) {
    callback = video.requestVideoFrameCallback((_, frame) => {
      callback = 0;
      processFrame(frame.mediaTime);
    });
  }
}

async function processFrame(time) {
  const current = generation;
  pending = true;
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
    const factor = Math.min(1, 384 / Math.max(w, h));
    const dw = Math.round(w * factor),
      dh = Math.round(h * factor);
    if (small.width !== dw || small.height !== dh) {
      small.width = dw;
      small.height = dh;
    }
    smallContext.drawImage(color, 0, 0, dw, dh);
    const jpeg = await new Promise((resolve) => small.toBlob(resolve, "image/jpeg", 0.9));
    if (current !== generation || document.hidden) return;

    if (isWorldMode()) {
      const resetFlag = worldNeedsReset;
      const wantBevDiff =
        $("#style").value === "world" && Boolean($("#diffusion-bev")?.checked) && Boolean(diffusionInfo.loaded);
      const query = new URLSearchParams({
        hfov: String(hfov),
        scale: String(scale),
        time: String(Math.max(0, time)),
        reset: String(resetFlag),
        diffuse_bev: String(wantBevDiff),
      });
      const response = await fetch("/world/frame?" + query.toString(), {
        method: "POST",
        headers: { "Content-Type": "image/jpeg" },
        body: jpeg,
        signal: AbortSignal.timeout(30000),
      });
      if (current !== generation || document.hidden) return;
      if (response.status === 429) {
        status.textContent = "Waiting for the GPU";
        return;
      }
      if (!response.ok)
        throw Error((await response.json().catch(() => ({}))).detail || "Live world request failed.");
      const rawHeader = response.headers.get("X-World");
      if (!rawHeader) throw Error("Missing live-world metadata.");
      const meta = JSON.parse(rawHeader);
      const bevDiffSeq = Number(response.headers.get("X-Diffusion-Bev-Seq") || "0");
      const bytes = await response.arrayBuffer();
      if (current !== generation || document.hidden) return;
      const delta = unpackWorldDelta(bytes);
      worldNeedsReset = false;
      latest = undefined;
      if (meta.reset) appliedBevDiffSeq = 0;
      scene.updateWorld(meta, delta);
      showTelemetry(meta);
      // Fetch the static-masked half-res live 3D depth grid (<0.5 ms localhost) to paint crisp photographic
      // buildings, trees, and crosswalks onto the world-space 3D frustum ring without blobby surfels.
      try {
        const meshRes = await fetch("/world/live-mesh", { signal: AbortSignal.timeout(5000) });
        if (current === generation && meshRes.status === 200) {
          const rawMeshMeta = meshRes.headers.get("X-World-Mesh");
          const meshBuf = await meshRes.arrayBuffer();
          if (current === generation && rawMeshMeta && meshBuf.byteLength > 0) {
            scene.updateLiveMesh(JSON.parse(rawMeshMeta), new Uint16Array(meshBuf), color);
          }
        }
      } catch {
        // Fallback gracefully to BEV + surfel layers if live mesh fetch fails.
      }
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
      acceptedContext.drawImage(color, 0, 0);
      latest = { cm: new Uint16Array(bytes), w: dw, h: dh, objects };
      renderLatest();
      showTelemetry(null);
    }

    $("#freeze-reference").disabled = $("#hfov").disabled = false;
    $("#reset-world").disabled = !isWorldMode();
    updateDiffusionControls();
    $("#empty").hidden = true;
    $("#time").textContent = time.toFixed(2) + " s";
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
    if (current === generation) fail(error);
  } finally {
    pending = false;
    schedule();
  }
}

async function resume() {
  const current = generation;
  running = true;
  scene.setPaused(false);
  try {
    if (video.ended) {
      video.currentTime = 0;
      worldNeedsReset = true;
    }
    video.srcObject?.getVideoTracks().forEach((track) => {
      track.enabled = true;
    });
    await video.play();
    if (current !== generation || document.hidden) return;
    $("#pause").textContent = "Pause";
    status.textContent = isWorldMode() ? "Building live 4D world…" : "Estimating depth…";
    schedule();
  } catch (error) {
    if (current === generation) fail(error);
  }
}

async function start(source, label) {
  stop();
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
  await resume();
}

$("#example").onclick = () => start("/sample", "Example recording");
$("#file").onchange = (event) => {
  const file = event.target.files[0];
  if (file) start(file, file.name);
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
  worldNeedsReset = true;
  appliedBevDiffSeq = 0;
  closeDiffusionView();
  scene.clearWorld();
  showTelemetry(null);
  fetch("/world/reset", { method: "POST" }).catch(() => {});
  status.textContent = "World memory cleared";
};

video.onended = () => {
  running = false;
  generation++;
  cancelScheduled();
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
    await start(stream, camera.selectedOptions[0].text);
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
  if (on && active && $("#style").value === "world" && diffusionInfo.available && appliedBevDiffSeq === 0) {
    fetch("/world/diffusion/bev", { method: "POST" })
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
updateDiffusionControls();
updateFidelityNote();
pollDiffusionStatus();

window.__liveDiffusion = {
  getStatus: () => diffusionInfo,
  diffuseView: runDiffuseView,
  triggerBev: async (steps = 6) => {
    const r = await fetch(`/world/diffusion/bev?steps=${steps}`, { method: "POST" });
    if (r.ok) pollDiffusionStatus();
    return r.ok;
  },
  fetchBev: fetchBevDiffusion,
  closeOverlay: closeDiffusionView,
};

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    generation++;
    cancelScheduled();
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
    stop();
    scene.dispose();
  }
});

fetch("/sample", { method: "HEAD" })
  .then((r) => {
    $("#example").hidden = !r.ok;
    if (r.ok && new URLSearchParams(location.search).has("example") && !active) $("#example").click();
  })
  .catch(() => {});
