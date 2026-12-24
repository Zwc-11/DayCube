import * as THREE from "/three/three.module.js";
import { createActors } from "./actors.js";
import { createWorldLayer } from "./world.js";
import { createActorInterpolator, rolloutEgoPose } from "./world-protocol.js";
import { cameraDisplacement, selectAdaptiveCameraOffset } from "./world-history.js";

function createNightEnvMap(renderer) {
  // Procedural night-city street reflection map baked via PMREMGenerator so metallic clearcoat
  // Tesla & traffic car surfaces pick up realistic streetlights, skyline reflections, and tail-light bounce.
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 256;
  const ctx = c.getContext("2d");
  const sky = ctx.createLinearGradient(0, 0, 0, 256);
  sky.addColorStop(0.0, "#05060c");
  sky.addColorStop(0.38, "#101222");
  sky.addColorStop(0.49, "#2a273d");
  sky.addColorStop(0.54, "#1a1724");
  sky.addColorStop(1.0, "#08070b");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, 512, 256);

  // Soft overhead streetlights & distant highway headlamp streaks for crisp car-roof clearcoat highlights.
  const streaks = [
    [60, 108, 42, "rgba(255,244,210,0.85)"],
    [155, 96, 36, "rgba(210,234,255,0.75)"],
    [256, 114, 54, "rgba(255,248,224,0.95)"],
    [358, 100, 38, "rgba(180,224,255,0.72)"],
    [452, 110, 44, "rgba(255,235,195,0.82)"],
    [210, 134, 34, "rgba(255,60,40,0.42)"],
    [390, 132, 30, "rgba(65,175,255,0.38)"],
  ];
  for (const [x, y, r, col] of streaks) {
    const g = ctx.createRadialGradient(x, y, 2, x, y, r);
    g.addColorStop(0, col);
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
  const srcTex = new THREE.CanvasTexture(c);
  srcTex.mapping = THREE.EquirectangularReflectionMapping;
  srcTex.colorSpace = THREE.SRGBColorSpace;
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envTarget = pmrem.fromEquirectangular(srcTex);
  srcTex.dispose();
  pmrem.dispose();
  return envTarget;
}

function createNightSkyDome() {
  // Deep midnight-indigo night sky dome with faint distant urban horizon glow & distant streetlight specks.
  const geo = new THREE.SphereGeometry(185, 32, 18);
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uZenith: { value: new THREE.Color(0x030306) },
      uMid: { value: new THREE.Color(0x0b0a14) },
      uHorizon: { value: new THREE.Color(0x1a1524) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uZenith;
      uniform vec3 uMid;
      uniform vec3 uHorizon;
      varying vec3 vDir;
      float hash(float n) { return fract(sin(n) * 43758.5453123); }
      void main() {
        float h = clamp(vDir.y, 0.0, 1.0);
        vec3 col = mix(uHorizon, uMid, smoothstep(0.0, 0.24, h));
        col = mix(col, uZenith, smoothstep(0.18, 0.72, h));
        // Subtle distant horizon city lights near elevation 0.01..0.055.
        float az = atan(vDir.x, vDir.z);
        float cell = floor(az * 26.0);
        float rnd = hash(cell * 17.3 + 4.1);
        float lightBand = exp(-pow((h - (0.016 + rnd * 0.022)) / 0.008, 2.0));
        float speck = smoothstep(0.76, 0.98, rnd) * smoothstep(0.45, 0.0, abs(fract(az * 26.0) - 0.5));
        vec3 lampCol = rnd > 0.92 ? vec3(1.0, 0.26, 0.22) : (rnd > 0.85 ? vec3(0.42, 0.92, 0.65) : vec3(1.0, 0.88, 0.66));
        col += lampCol * lightBand * speck * 0.52;
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = -2;
  return {
    mesh,
    dispose() {
      geo.dispose();
      mat.dispose();
    },
  };
}

export function createScene(stage, { onOrbitChange, onViewChange } = {}) {
  let tangent = Math.tan(THREE.MathUtils.degToRad(75 / 2));
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  renderer.setClearColor(0x07070c);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.16;
  stage.prepend(renderer.domElement);

  const scene = new THREE.Scene();
  const envTarget = createNightEnvMap(renderer);
  scene.environment = envTarget.texture;

  const worldFog = new THREE.FogExp2(0x07070c, 0.0052);
  const camera = new THREE.PerspectiveCamera(54, 1, 0.08, 320);

  // Night-street studio lighting + overhead streetlamp follow-light so metallic cars gleam in 3D.
  const hemiLight = new THREE.HemisphereLight(0xd2e0ff, 0x242030, 1.45);
  const keyLight = new THREE.DirectionalLight(0xfff4e2, 1.75);
  keyLight.position.set(16, 30, 14);
  const rimLight = new THREE.DirectionalLight(0x88c8ff, 1.15);
  rimLight.position.set(-20, 14, -18);
  const egoStreetLamp = new THREE.PointLight(0xfff4df, 1.5, 42, 1.4);
  egoStreetLamp.position.set(4.5, 10.5, 5.5);
  scene.add(hemiLight, keyLight, rimLight, egoStreetLamp);

  const skyDome = createNightSkyDome();
  scene.add(skyDome.mesh);

  const grid = new THREE.GridHelper(160, 80, 0x263242, 0x121822);
  grid.position.set(0, -1.55, -28);
  grid.renderOrder = -1;
  grid.material.depthWrite = false;
  grid.material.transparent = true;
  grid.material.opacity = 0.34;
  scene.add(grid);

  const marker = new THREE.Mesh(
    new THREE.BoxGeometry(0.62, 0.33, 0.19),
    new THREE.MeshBasicMaterial({ color: 0x3ba8ff }),
  );
  const rays = new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(
      [
        [-0.9, -0.4, -1.3],
        [0.9, -0.4, -1.3],
        [0.9, 0.4, -1.3],
        [-0.9, 0.4, -1.3],
      ].flatMap((p) => [new THREE.Vector3(), new THREE.Vector3(...p)]),
    ),
    new THREE.LineBasicMaterial({ color: 0x5c8ab8 }),
  );
  scene.add(marker, rays);

  const surface = new THREE.Mesh(
    new THREE.BufferGeometry(),
    new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, toneMapped: false }),
  );
  surface.frustumCulled = false;
  scene.add(surface);

  const worldLayer = createWorldLayer();
  worldLayer.group.visible = false;
  scene.add(worldLayer.group);

  const actors = createActors(24);
  scene.add(actors.group);

  const interpolator = createActorInterpolator();
  let mode = "world"; // "world" | "world-observed" | "surface" | "traffic"
  let hasWorldFrame = false;
  let lastEgo = {
    position: [0, 0, 0],
    rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    velocity: [0, 0, 0],
    speed_mps: 0,
    yaw_rate_rps: 0,
    ground_y: -1.55,
  };
  let lastEgoMs = 0;
  let showPaths = true;
  let showDiffusionBev = true;
  let rolloutS = 0;
  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d", { alpha: false });
  const maskCanvas = document.createElement("canvas");
  const maskCtx = maskCanvas.getContext("2d", { alpha: false });
  const refCanvas = document.createElement("canvas");
  const refCtx = refCanvas.getContext("2d", { alpha: false });

  const tags = Array.from({ length: 24 }, () => {
    const tag = document.createElement("span");
    tag.className = "object-tag";
    tag.hidden = true;
    stage.append(tag);
    return { tag, position: new THREE.Vector3(), left: 0, top: 0, surfaceY: 0, iconY: 0 };
  });
  const projected = new THREE.Vector3();
  const egoPos = new THREE.Vector3();
  const egoFwd = new THREE.Vector3(0, 0, -1);
  const camTarget = new THREE.Vector3();
  const camOffset = new THREE.Vector3();

  let viewportWidth = 0;
  let viewportHeight = 0;
  let tagCount = 0;
  let showTags = false;

  let texture;
  let positions;
  let indices;
  let view = "chase";
  let angle = 0;
  let pitchOffset = 0;
  let zoomScale = 1;
  let width = 0;
  let height = 0;
  let cols = 0;
  let rows = 0;
  let paused = false;
  let rafId = 0;
  let renderFrames = 0;
  let acceptedFrameDraws = 0;
  let reprojectedDraws = 0;
  let lastRenderWallMs = 0;
  const drawIntervalsMs = [];
  let viewRev = 0;
  let firstDrawMs = null;
  let firstShaderCompileMs = null;
  let inspectLayer = "composite";
  let cameraFixedMode = true;
  let customCameraOffset = null; // null | { heightM: number, backM: number }
  let prevAdaptiveHeightM = null;
  let prevAdaptiveBackM = null;
  let lastCameraReport = {
    fixedMode: true,
    view: "chase",
    sceneType: "street",
    requestedHeightM: 5.2,
    achievedHeightM: 5.2,
    requestedBackM: 16.8,
    achievedBackM: 16.8,
    supportScore: null,
    chosenFraction: 1,
  };

  function bumpView(reason) {
    viewRev += 1;
    onViewChange?.(viewRev, reason);
    return viewRev;
  }

  function releaseTransientBuffers() {
    captureCanvas.width = captureCanvas.height = 0;
    maskCanvas.width = maskCanvas.height = 0;
    refCanvas.width = refCanvas.height = 0;
  }

  function isWorldMode() {
    return mode === "world" || mode === "world-observed";
  }

  function placeTags() {
    for (let i = 0; i < tags.length; i++) {
      const item = tags[i];
      item.tag.hidden = true;
      if (!showTags || i >= tagCount) continue;
      projected.copy(item.position).project(camera);
      if (Math.abs(projected.x) > 0.95 || Math.abs(projected.y) > 0.93 || Math.abs(projected.z) > 1) continue;
      item.left = ((projected.x + 1) * stage.clientWidth) / 2;
      item.top = ((1 - projected.y) * stage.clientHeight) / 2;
      let crowded = false;
      for (let j = 0; j < i; j++) {
        if (
          !tags[j].tag.hidden &&
          Math.abs(tags[j].left - item.left) < 96 &&
          Math.abs(tags[j].top - item.top) < 20
        ) {
          crowded = true;
          break;
        }
      }
      if (crowded) continue;
      item.tag.style.left = item.left + "px";
      item.tag.style.top = item.top + "px";
      item.tag.hidden = false;
    }
  }

  function positionCamera(nowMs) {
    const aspect = stage.clientWidth / Math.max(1, stage.clientHeight);
    camera.aspect = aspect;
    const driver = view === "driver";

    if (isWorldMode()) {
      const r = lastEgo.rotation;
      egoFwd.set(-r[2], -r[5], -r[8]);
      if (egoFwd.lengthSq() < 1e-6) egoFwd.set(0, 0, -1);
      else egoFwd.normalize();
      const baseYaw = Math.atan2(-egoFwd.x, -egoFwd.z);
      let egoYaw = baseYaw;
      if (rolloutS > 0) {
        const rolled = rolloutEgoPose(
          lastEgo.position,
          baseYaw,
          lastEgo.speed_mps,
          lastEgo.yaw_rate_rps ?? 0,
          rolloutS,
        );
        egoPos.set(rolled.x, lastEgo.position[1], rolled.z);
        egoYaw = rolled.yaw;
        egoFwd.set(-Math.sin(egoYaw), 0, -Math.cos(egoYaw));
      } else {
        const extraS = !paused && lastEgoMs > 0 ? Math.min(0.14, Math.max(0, (nowMs - lastEgoMs) / 1000)) : 0;
        egoPos.set(
          lastEgo.position[0] + lastEgo.velocity[0] * extraS,
          lastEgo.position[1],
          lastEgo.position[2] + lastEgo.velocity[2] * extraS,
        );
      }

      skyDome.mesh.position.set(egoPos.x, lastEgo.ground_y, egoPos.z);
      egoStreetLamp.position.set(egoPos.x + 4.5, lastEgo.ground_y + 10.5, egoPos.z + 5.5);

      camera.fov = driver ? 58 : 50;
      const sceneType = worldLayer.getSceneType();
      const histStats = worldLayer.getHistoryStats();
      const poseQuality = lastEgo.pose_quality ?? 1.0;

      if (customCameraOffset) {
        const orbitYaw = egoYaw + THREE.MathUtils.degToRad(angle);
        const sel = selectAdaptiveCameraOffset({
          requestedHeightM: customCameraOffset.heightM,
          requestedBackM: customCameraOffset.backM,
          fixedMode: cameraFixedMode,
          coverageScore: Math.min(1, (histStats.coverageFraction || 0) * 1.6),
          poseQuality,
          stretchFraction: histStats.stretchFraction || 0,
          prevAchievedHeightM: prevAdaptiveHeightM,
          prevAchievedBackM: prevAdaptiveBackM,
        });
        prevAdaptiveHeightM = sel.achievedHeightM;
        prevAdaptiveBackM = sel.achievedBackM;
        lastCameraReport = { ...sel, view, sceneType };
        const fx = -Math.sin(orbitYaw);
        const fz = -Math.cos(orbitYaw);
        camera.position.set(
          egoPos.x - fx * sel.achievedBackM,
          egoPos.y + sel.achievedHeightM,
          egoPos.z - fz * sel.achievedBackM,
        );
        camTarget.set(
          egoPos.x + fx * 6.0,
          egoPos.y + sel.achievedHeightM * 0.25,
          egoPos.z + fz * 6.0,
        );
        camera.lookAt(camTarget);
      } else if (driver) {
        lastCameraReport = {
          fixedMode: true,
          view: "driver",
          sceneType,
          requestedHeightM: 0,
          achievedHeightM: 0,
          requestedBackM: 0,
          achievedBackM: 0,
          supportScore: null,
          chosenFraction: 1,
        };
        camera.position.copy(egoPos);
        camTarget.copy(egoPos).addScaledVector(egoFwd, 10);
        camera.lookAt(camTarget);
      } else if (sceneType !== "street" && view === "chase") {
        // Walk / indoor follow view: just behind and above the camera path so railings, walls, and people stay close.
        const orbitYaw = egoYaw + THREE.MathUtils.degToRad(angle);
        const reqBack = Math.max(0.4, 2.2 * zoomScale);
        const reqHeight = Math.max(0.1, 0.65 * zoomScale + pitchOffset * 0.08);
        const sel = selectAdaptiveCameraOffset({
          requestedHeightM: reqHeight,
          requestedBackM: reqBack,
          fixedMode: cameraFixedMode,
          coverageScore: Math.min(1, (histStats.coverageFraction || 0) * 1.5),
          poseQuality,
          stretchFraction: histStats.stretchFraction || 0,
          prevAchievedHeightM: prevAdaptiveHeightM,
          prevAchievedBackM: prevAdaptiveBackM,
        });
        prevAdaptiveHeightM = sel.achievedHeightM;
        prevAdaptiveBackM = sel.achievedBackM;
        lastCameraReport = { ...sel, view, sceneType };
        const lookAhead = 3.2;
        camTarget.set(
          egoPos.x - Math.sin(egoYaw) * lookAhead,
          egoPos.y - 0.15,
          egoPos.z - Math.cos(egoYaw) * lookAhead,
        );
        camera.position.set(
          egoPos.x + Math.sin(orbitYaw) * sel.achievedBackM,
          egoPos.y + sel.achievedHeightM,
          egoPos.z + Math.cos(orbitYaw) * sel.achievedBackM,
        );
        camera.lookAt(camTarget);
      } else {
        // Framed 1:1 with Tesla FSD V15 Chase perspective: full ego Tesla + glowing red tail wash comfortably
        // visible in lower-center third, vivid blue FSD path sweeping ahead, smooth 360° street-level drag orbit.
        const orbitYaw = egoYaw + THREE.MathUtils.degToRad(angle);
        const lookAhead = view === "overhead" ? 12.0 : 5.6;
        const reqBack = (view === "overhead" ? 26.5 : 16.8) * zoomScale;
        const reqHeight = Math.max(1.15, (view === "overhead" ? 32.0 : 5.2) * zoomScale + pitchOffset * 0.28);
        const sel = selectAdaptiveCameraOffset({
          requestedHeightM: reqHeight,
          requestedBackM: reqBack,
          fixedMode: cameraFixedMode,
          coverageScore: Math.min(1, (histStats.coverageFraction || 0) * 1.6),
          poseQuality,
          stretchFraction: histStats.stretchFraction || 0,
          prevAchievedHeightM: prevAdaptiveHeightM,
          prevAchievedBackM: prevAdaptiveBackM,
        });
        prevAdaptiveHeightM = sel.achievedHeightM;
        prevAdaptiveBackM = sel.achievedBackM;
        lastCameraReport = { ...sel, view, sceneType };
        const useBack = cameraFixedMode ? reqBack : Math.max(4.0, sel.achievedBackM);
        const useHeight = cameraFixedMode ? reqHeight : Math.max(1.15, sel.achievedHeightM);
        lastCameraReport.achievedBackM = Number(useBack.toFixed(4));
        lastCameraReport.achievedHeightM = Number(useHeight.toFixed(4));
        lastCameraReport.offsetOrigin = "look-at";
        camTarget.set(
          egoPos.x - Math.sin(egoYaw) * lookAhead,
          lastEgo.ground_y + 1.05,
          egoPos.z - Math.cos(egoYaw) * lookAhead,
        );
        camOffset.set(Math.sin(orbitYaw) * useBack, useHeight, Math.cos(orbitYaw) * useBack);
        camera.position.copy(camTarget).add(camOffset);
        camera.lookAt(camTarget);
      }
      lastCameraReport.offsetOrigin ??= "ego";
      cameraDisplacement(camera.position, egoPos, egoYaw, lastCameraReport);
      grid.position.set(
        Math.round(egoPos.x / 2) * 2,
        lastEgo.ground_y - 0.03,
        Math.round(egoPos.z / 2) * 2,
      );
    } else {
      camera.fov = driver
        ? THREE.MathUtils.radToDeg(2 * Math.atan(tangent / Math.min(aspect, Math.max(0.25, width / Math.max(1, height)))))
        : 54;
      const yaw = THREE.MathUtils.degToRad(angle);
      const target = driver ? 1 : view === "overhead" ? 22 : 10;
      const distance = (view === "overhead" ? 27 : 13) * zoomScale;
      if (driver) camera.position.set(0, 0, 0);
      else
        camera.position.set(
          Math.sin(yaw) * distance,
          Math.max(1.2, (view === "overhead" ? 34 : 3.4) * zoomScale + pitchOffset * 0.2),
          Math.cos(yaw) * distance - target,
        );
      camera.lookAt(0, 0, -target);
      grid.position.set(0, -1.55, -28);
    }
    camera.updateProjectionMatrix();
  }

  function updateWorldTags(items) {
    tagCount = 0;
    for (const actor of items) {
      if (tagCount >= tags.length || actor.opacity < 0.25) break;
      const item = tags[tagCount++];
      const [x, y, z] = actor.position;
      const yTop = actor.dynamic ? y + actor.size[1] + 0.55 : lastEgo.ground_y + 4.7;
      item.position.set(x, yTop, z);
      const kmh = Math.round(Math.hypot(actor.velocity[0], actor.velocity[2]) * 3.6);
      const speedTag = actor.dynamic && kmh >= 3 ? ` · ${kmh} km/h` : "";
      item.tag.textContent = `${actor.label} #${actor.id}${speedTag}`;
    }
  }

  function renderOnce(nowMs = performance.now(), { isAcceptedFrame = false } = {}) {
    const ready = isWorldMode() ? hasWorldFrame : width > 0;
    if (document.hidden || !ready || !stage.clientHeight) return false;

    let animating = false;
    if (isWorldMode()) {
      const sample = interpolator.sample(nowMs, rolloutS);
      animating = !paused && sample.animating;
      const showModels = mode === "world";
      const unknownInspect = inspectLayer === "unknown";
      const streetEnv = worldLayer.getSceneType() === "street";
      scene.fog = unknownInspect || !streetEnv ? null : worldFog;
      renderer.setClearColor(unknownInspect ? 0x26152b : streetEnv ? 0x07070c : 0x111319);
      skyDome.mesh.visible = showModels && streetEnv && !unknownInspect;
      worldLayer.group.visible = true;
      worldLayer.setShowObservedDynamic(mode === "world-observed");
      worldLayer.setShowDiffusionBev(showModels && showDiffusionBev && streetEnv && !unknownInspect);
      worldLayer.updateEgo(lastEgo, view !== "driver", showPaths, rolloutS, nowMs);
      worldLayer.updatePredictions(sample.items, lastEgo.ground_y, showPaths && !unknownInspect);
      const rE = lastEgo.rotation;
      const eYaw = Math.atan2(rE[2], rE[8]);
      actors.group.visible = showModels && !unknownInspect;
      if (actors.group.visible) actors.updateWorld(sample.items, lastEgo.ground_y, lastEgo.position, eYaw);
      updateWorldTags(sample.items);
      surface.visible = false;
      marker.visible = rays.visible = false;
      // Clean Tesla FSD V15 night-road environment has no wireframe debug grid (grid stays in observed/legacy/unknown views).
      grid.visible = (!showModels || unknownInspect) && view !== "driver";
    } else {
      const trafficMode = mode === "traffic";
      scene.fog = null;
      renderer.setClearColor(0x07070c);
      skyDome.mesh.visible = false;
      worldLayer.group.visible = false;
      surface.visible = !trafficMode;
      actors.group.visible = trafficMode;
      marker.visible = rays.visible = view !== "driver";
      grid.visible = trafficMode || view !== "driver";
    }

    positionCamera(nowMs);
    if (viewportWidth !== stage.clientWidth || viewportHeight !== stage.clientHeight) {
      viewportWidth = stage.clientWidth;
      viewportHeight = stage.clientHeight;
      renderer.setSize(viewportWidth, viewportHeight, false);
      bumpView("viewport");
    }
    const renderStart = renderFrames === 0 ? performance.now() : 0;
    renderer.render(scene, camera);
    const renderEnd = performance.now();
    if (renderFrames === 0) {
      firstDrawMs = renderEnd;
      firstShaderCompileMs = Number((firstDrawMs - renderStart).toFixed(2));
    }
    if (lastRenderWallMs > 0) {
      const interval = renderEnd - lastRenderWallMs;
      if (interval > 0.5 && interval < 500) {
        if (drawIntervalsMs.length >= 300) drawIntervalsMs.shift();
        drawIntervalsMs.push(interval);
      }
    }
    lastRenderWallMs = renderEnd;
    renderFrames++;
    if (isAcceptedFrame) acceptedFrameDraws++;
    else reprojectedDraws++;
    placeTags();
    return animating;
  }

  function stopLoop() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  function tick(nowMs) {
    rafId = 0;
    const keepGoing = renderOnce(nowMs);
    if (keepGoing && !paused && !document.hidden) {
      rafId = requestAnimationFrame(tick);
    }
  }

  function wakeLoop() {
    if (document.hidden) return;
    if (!rafId) rafId = requestAnimationFrame(tick);
  }

  function draw() {
    renderOnce(performance.now());
  }

  function prepare(w, h, color) {
    width = w;
    height = h;
    cols = w;
    rows = h;
    positions = new Float32Array(cols * rows * 3);
    const uvs = new Float32Array(cols * rows * 2);
    indices = new Uint32Array((cols - 1) * (rows - 1) * 6);
    for (let y = 0; y < rows; y++)
      for (let x = 0; x < cols; x++) {
        const i = (y * cols + x) * 2;
        uvs[i] = (x + 0.5) / w;
        uvs[i + 1] = 1 - (y + 0.5) / h;
      }
    surface.geometry.dispose();
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage),
    );
    geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    geometry.setIndex(new THREE.BufferAttribute(indices, 1).setUsage(THREE.DynamicDrawUsage));
    surface.geometry = geometry;
    texture?.dispose();
    texture = new THREE.CanvasTexture(color);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.generateMipmaps = false;
    texture.minFilter = THREE.LinearFilter;
    surface.material.map = texture;
    surface.material.needsUpdate = true;
  }

  function update(cm, w, h, color, objects, scale, hfov) {
    tangent = Math.tan(THREE.MathUtils.degToRad(hfov / 2));
    if (w !== width || h !== height || texture?.image !== color) prepare(w, h, color);
    const focal = w / (2 * tangent);
    let cursor = 0;
    function triangle(a, b, c) {
      const za = -positions[a * 3 + 2];
      const zb = -positions[b * 3 + 2];
      const zc = -positions[c * 3 + 2];
      const near = Math.min(za, zb, zc);
      if (near > 0 && Math.max(za, zb, zc) - near <= Math.max(0.6, near * 0.22)) {
        indices[cursor++] = a;
        indices[cursor++] = b;
        indices[cursor++] = c;
      }
    }
    for (let y = 0; y < rows; y++)
      for (let x = 0; x < cols; x++) {
        const i = y * cols + x;
        const z = (cm[i] / 100) * scale;
        positions[i * 3] = ((x + 0.5 - w / 2) * z) / focal;
        positions[i * 3 + 1] = ((h / 2 - y - 0.5) * z) / focal;
        positions[i * 3 + 2] = -z;
        if (x && y) {
          triangle(i - cols - 1, i - 1, i);
          triangle(i - cols - 1, i, i - cols);
        }
      }
    surface.geometry.attributes.position.needsUpdate = true;
    surface.geometry.index.needsUpdate = true;
    surface.geometry.setDrawRange(0, cursor);
    texture.needsUpdate = true;
    actors.update(objects, tangent, scale);
    tagCount = 0;
    for (const object of objects) {
      if (object.depth_m === null) continue;
      const item = tags[tagCount++];
      const [left, top, right] = object.box;
      const z = object.depth_m * scale;
      item.position.set((((left + right) / 2 - 0.5) * w * z) / focal, ((0.5 - top) * h * z) / focal, -z);
      item.surfaceY = item.position.y;
      item.iconY = { "traffic light": 3.1, truck: 2.0, bus: 2.0 }[object.label] ?? 0.45;
      if (mode === "traffic") item.position.y = item.iconY;
      item.tag.textContent = object.label + " " + Math.round(100 * object.confidence) + "%";
    }
    draw();
  }

  function updateWorld(meta, delta) {
    const nowMs = performance.now();
    if (meta.reset) {
      interpolator.clear();
    }
    worldLayer.applyDelta(delta, meta);
    lastEgo = meta.ego;
    lastEgoMs = nowMs;
    hasWorldFrame = true;
    interpolator.ingest(meta.actors, nowMs);
    renderOnce(nowMs);
    if (!paused) wakeLoop();
  }

  /** Atomically apply one validated world delta and its exact paired depth mesh + color texture in one render pass. */
  function updateWorldFrame(meta, delta, meshCm, colorSource, options = {}) {
    const nowMs = performance.now();
    if (options.repeatPrimary) {
      worldLayer.setBufferedFillEntries(options.fillEntries, meta.mesh.c2w, meshCm, meta.mesh);
      renderOnce(nowMs);
      return;
    }
    if (meta.reset) {
      interpolator.clear();
      prevAdaptiveHeightM = null;
      prevAdaptiveBackM = null;
    }
    if (delta) {
      worldLayer.applyDelta(delta, meta);
    }
    const fillEntries = options.fillEntries ?? null;
    if (meta.mesh && meshCm && colorSource) {
      worldLayer.updateLiveMesh(
        {
          ...meta.mesh,
          session_id: meta.session_id,
          generation: meta.generation,
          seq: meta.seq,
          media_time_s: meta.media_time_s,
        },
        meshCm,
        colorSource,
        meta,
        fillEntries,
      );
    }
    lastEgo = options.refinedEgo || meta.ego;
    lastEgoMs = nowMs;
    hasWorldFrame = true;
    interpolator.ingest(options.refinedActors || meta.actors, nowMs);
    renderOnce(nowMs, { isAcceptedFrame: true });
    if (!paused) wakeLoop();
  }

  // Interactive 360-degree touch/mouse orbit + wheel zoom + double-click recenter directly on the full-screen canvas.
  let dragging = false;
  let dragX = 0;
  let dragY = 0;
  function onPointerDown(event) {
    if (event.button !== 0 || view === "driver") return;
    dragging = true;
    dragX = event.clientX;
    dragY = event.clientY;
    canvas.setPointerCapture?.(event.pointerId);
    stage.classList.add("dragging");
  }
  function onPointerMove(event) {
    if (!dragging) return;
    const dx = event.clientX - dragX;
    const dy = event.clientY - dragY;
    dragX = event.clientX;
    dragY = event.clientY;
    angle = ((((angle - dx * 0.45 + 180) % 360) + 360) % 360) - 180;
    pitchOffset = THREE.MathUtils.clamp(pitchOffset + dy * 0.35, -14, 48);
    bumpView("orbit");
    onOrbitChange?.(Math.round(angle));
    draw();
  }
  function onPointerUp(event) {
    if (!dragging) return;
    dragging = false;
    canvas.releasePointerCapture?.(event.pointerId);
    stage.classList.remove("dragging");
  }
  function onDoubleClick() {
    if (view === "driver") return;
    angle = 0;
    pitchOffset = 0;
    zoomScale = 1;
    bumpView("recenter");
    onOrbitChange?.(0);
    draw();
  }
  function onWheel(event) {
    if (view === "driver") return;
    event.preventDefault();
    zoomScale = THREE.MathUtils.clamp(zoomScale * (1 + event.deltaY * 0.001), 0.42, 2.35);
    bumpView("zoom");
    draw();
  }

  const canvas = renderer.domElement;
  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerUp);
  canvas.addEventListener("dblclick", onDoubleClick);
  canvas.addEventListener("wheel", onWheel, { passive: false });

  const resize = new ResizeObserver(draw);
  resize.observe(stage);

  return {
    update,
    updateWorld,
    updateWorldFrame,
    applyWorldDelta: worldLayer.applyDelta,
    updateLiveMesh(meshMeta, cm, colorSource) {
      worldLayer.updateLiveMesh(meshMeta, cm, colorSource);
      draw();
    },
    draw,
    setPaused(value) {
      paused = value;
      if (paused) stopLoop();
      else if (isWorldMode() && hasWorldFrame) wakeLoop();
    },
    setView(name, degrees, resetGesture = false) {
      view = name;
      angle = degrees;
      if (resetGesture) {
        pitchOffset = 0;
        zoomScale = 1;
      }
      bumpView("view");
      draw();
    },
    setLabels(value) {
      showTags = value;
      draw();
    },
    setPaths(value) {
      showPaths = value;
      draw();
    },
    setShowDiffusionBev(value) {
      showDiffusionBev = Boolean(value);
      worldLayer.setShowDiffusionBev(mode === "world" && showDiffusionBev);
      draw();
    },
    applyDiffusionBev(rgbaBytes, meta) {
      worldLayer.applyDiffusionBev(rgbaBytes, meta);
      worldLayer.setShowDiffusionBev(mode === "world" && showDiffusionBev);
      draw();
    },
    clearDiffusionBev() {
      worldLayer.clearDiffusionBev();
      draw();
    },
    setHistorySlots(n) {
      worldLayer.setHistorySlots(n);
      bumpView("history_slots");
      draw();
    },
    getHistorySlots() {
      return worldLayer.getHistorySlots();
    },
    getHistoryStats() {
      return worldLayer.getHistoryStats();
    },
    setInspectLayer(layer) {
      inspectLayer = layer || "composite";
      worldLayer.setInspectLayer(inspectLayer);
      bumpView("inspect_layer");
      draw();
    },
    getInspectLayer() {
      return inspectLayer;
    },
    setCameraPolicy({ fixedMode, customOffset } = {}) {
      if (typeof fixedMode === "boolean") cameraFixedMode = fixedMode;
      if (customOffset !== undefined) {
        customCameraOffset = customOffset;
        prevAdaptiveHeightM = null;
        prevAdaptiveBackM = null;
      }
      bumpView("camera_policy");
      draw();
    },
    getCameraReport() {
      return { ...lastCameraReport };
    },
    getSceneType() {
      return worldLayer.getSceneType();
    },
    getViewState() {
      return {
        viewRev,
        view,
        angle,
        pitchOffset,
        zoomScale,
        rolloutS,
        inspectLayer,
        historySlots: worldLayer.getHistorySlots(),
        camera: { ...lastCameraReport },
        viewport: [viewportWidth || stage.clientWidth, viewportHeight || stage.clientHeight],
      };
    },
    getRenderStats() {
      const sorted = drawIntervalsMs.slice().sort((a, b) => a - b);
      const pick = (q) => (sorted.length ? sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1))] : null);
      const medMs = pick(0.5);
      const p95Ms = pick(0.95);
      return {
        renderFrames,
        acceptedFrameDraws,
        reprojectedDraws,
        medianDrawIntervalMs: medMs === null ? null : Number(medMs.toFixed(2)),
        p95DrawIntervalMs: p95Ms === null ? null : Number(p95Ms.toFixed(2)),
        drawFps: medMs && medMs > 0 ? Number((1000 / medMs).toFixed(1)) : 0,
        firstDrawMs,
        firstShaderCompileMs,
        viewRev,
      };
    },
    resetRenderStats() {
      drawIntervalsMs.length = 0;
      acceptedFrameDraws = 0;
      reprojectedDraws = 0;
      lastRenderWallMs = 0;
    },
    releaseTransientBuffers,
    async captureObservedPair(outW = 512, outH = 320, refSource = null) {
      if (!isWorldMode() || !hasWorldFrame) return null;
      const savedGrid = grid.visible;
      const savedSky = skyDome.mesh.visible;
      const savedActors = actors.group.visible;
      const savedFog = scene.fog;
      const savedTone = renderer.toneMapping;
      const savedClear = renderer.getClearColor(new THREE.Color());
      const nowMs = performance.now();
      const stamp = {
        viewRev,
        view,
        angle,
        pitchOffset,
        zoomScale,
        rolloutS,
        viewport: [viewportWidth || stage.clientWidth, viewportHeight || stage.clientHeight],
        capturedAtMs: nowMs,
      };

      // Freeze reference image synchronously from the exact same render state before async encoding.
      const hasRef = Boolean(refSource && refSource.width > 0 && refSource.height > 0);
      if (hasRef) {
        if (refCanvas.width !== refSource.width || refCanvas.height !== refSource.height) {
          refCanvas.width = refSource.width;
          refCanvas.height = refSource.height;
        }
        refCtx.drawImage(refSource, 0, 0);
      }

      if (captureCanvas.width !== outW || captureCanvas.height !== outH) {
        captureCanvas.width = outW;
        captureCanvas.height = outH;
      }
      if (maskCanvas.width !== outW || maskCanvas.height !== outH) {
        maskCanvas.width = outW;
        maskCanvas.height = outH;
      }

      // Render both observed scene and exact binary mask synchronously from one frozen state,
      // and always restore live scene state in finally before any async blob encoding.
      try {
        positionCamera(nowMs);
        grid.visible = false;
        skyDome.mesh.visible = false;
        actors.group.visible = false;
        scene.fog = null;
        renderer.toneMapping = THREE.NoToneMapping;
        worldLayer.setShowDiffusionBev(false);

        // Pass 1: clean observed static 3D world (raw observed BEV + carved 3D surfels, no procedural asphalt/sky/proxies).
        worldLayer.setMaskCaptureMode(false, true);
        worldLayer.updateEgo(lastEgo, false, false, rolloutS, nowMs);
        worldLayer.updatePredictions([], lastEgo.ground_y, false);
        renderer.setClearColor(0x808080);
        renderer.render(scene, camera);
        captureCtx.drawImage(renderer.domElement, 0, 0, outW, outH);

        // Pass 2: exact binary observed-pixel mask (white = observed static geometry, black = unseen void).
        worldLayer.setMaskCaptureMode(true, true);
        renderer.setClearColor(0x000000);
        renderer.render(scene, camera);
        maskCtx.drawImage(renderer.domElement, 0, 0, outW, outH);
      } finally {
        worldLayer.setMaskCaptureMode(false, false);
        renderer.setClearColor(savedClear);
        renderer.toneMapping = savedTone;
        grid.visible = savedGrid;
        skyDome.mesh.visible = savedSky;
        actors.group.visible = savedActors;
        scene.fog = savedFog;
        worldLayer.setShowDiffusionBev(mode === "world" && showDiffusionBev);
        renderOnce(nowMs);
      }

      const [sceneBlob, maskBlob, refBlob] = await Promise.all([
        new Promise((resolve) => captureCanvas.toBlob(resolve, "image/png")),
        new Promise((resolve) => maskCanvas.toBlob(resolve, "image/png")),
        hasRef ? new Promise((resolve) => refCanvas.toBlob(resolve, "image/jpeg", 0.9)) : Promise.resolve(null),
      ]);
      return { sceneBlob, maskBlob, refBlob, stamp };
    },
    setRollout(seconds) {
      rolloutS = Math.max(0, Math.min(3, Number(seconds) || 0));
      bumpView("rollout");
      draw();
    },
    setMode(nextMode) {
      mode = nextMode;
      bumpView("mode");
      if (!isWorldMode()) {
        stopLoop();
        for (let i = 0; i < tagCount; i++) {
          tags[i].position.y = mode === "traffic" ? tags[i].iconY : tags[i].surfaceY;
        }
      } else if (hasWorldFrame && !paused) {
        wakeLoop();
      }
      draw();
    },
    setTraffic(value) {
      this.setMode(value ? "traffic" : "surface");
    },
    clearWorld() {
      stopLoop();
      hasWorldFrame = false;
      worldLayer.clear();
      interpolator.clear();
      actors.clear();
      tagCount = 0;
      tags.forEach(({ tag }) => {
        tag.hidden = true;
      });
    },
    clear() {
      stopLoop();
      width = 0;
      hasWorldFrame = false;
      releaseTransientBuffers();
      worldLayer.clear();
      interpolator.clear();
      actors.clear();
      tagCount = 0;
      tags.forEach(({ tag }) => {
        tag.hidden = true;
      });
      if (!document.hidden) renderer.clear();
    },
    getFrameCount() {
      return renderFrames;
    },
    dispose() {
      stopLoop();
      releaseTransientBuffers();
      resize.disconnect();
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerUp);
      canvas.removeEventListener("dblclick", onDoubleClick);
      canvas.removeEventListener("wheel", onWheel);
      worldLayer.dispose();
      actors.dispose();
      skyDome.dispose();
      envTarget.dispose();
      texture?.dispose();
      for (const item of [surface, marker, rays, grid]) {
        item.geometry.dispose();
        item.material.dispose();
      }
      renderer.dispose();
    },
  };
}
