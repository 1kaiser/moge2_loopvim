import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import {
  DEFAULT_HF_REPO,
  MODEL_CACHE_NAME,
  MODEL_FILES,
  clearModelCache,
  fetchCachedModelBytes,
  normalizeHfRepo,
  resolveModelUrl,
} from "./model_registry.js";
import {
  MOGE_OUT_H,
  MOGE_OUT_W,
  SOLV_H,
  SOLV_W,
  exportMeshToGlb,
  exportRadiometricPly,
  fuseDualTierThermalMesh,
  parseRawThermalU16,
  runMultiViewFusionPanoramic,
  safeUnprojectMoGeGltf,
  unprojectLoopViMViewGltf,
} from "./thermal_and_geometry.js";

const $ = (id) => document.getElementById(id);
const gpuBadge = $("gpuBadge");
const statusBadge = $("statusBadge");
const presetSelect = $("presetSelect");
const loadPresetBtn = $("loadPresetBtn");
const fileUploadInput = $("fileUploadInput");
const rotatePortraitChk = $("rotatePortraitChk");
const framesGrid = $("framesGrid");
const modelSourceSelect = $("modelSourceSelect");
const hfRepoInput = $("hfRepoInput");
const clearCacheBtn = $("clearCacheBtn");
const viewModeSelect = $("viewModeSelect");
const loopStepsSelect = $("loopStepsSelect");
const depthModelSelect = $("depthModelSelect");
const downloadProgressEl = $("downloadProgress");
const enableThermalChk = $("enableThermalChk");
const enableF3Chk = $("enableF3Chk");
const enableThOnlyChk = $("enableThOnlyChk");
const enablePanoCropChk = $("enablePanoCropChk");
const meshStrideSelect = $("meshStrideSelect");
const runBtn = $("runBtn");
const dlRgbGlbBtn = $("dlRgbGlbBtn");
const dlThOnlyGlbBtn = $("dlThOnlyGlbBtn");
const dlPlyBtn = $("dlPlyBtn");
const logBox = $("logBox");
const viewportWrap = $("viewportWrap");
const sceneCanvas = $("sceneCanvas");
const splitDivider = $("splitDivider");
const pillLeft = $("pillLeft");
const pillRight = $("pillRight");
const splitSlider = $("splitSlider");
const btnSplitRgb = $("btnSplitRgb");
const btnSplitHalf = $("btnSplitHalf");
const btnSplitTh = $("btnSplitTh");
const btnBgToggle = $("btnBgToggle");
const btnFlyby = $("btnFlyby");
const btnCircle = $("btnCircle");
const btnFrusta = $("btnFrusta");
const btnResetCam = $("btnResetCam");
const colorbarHud = $("colorbarHud");
const cbarMax = $("cbarMax");
const cbarMin = $("cbarMin");
const refsBtn = $("refsBtn");
const refsModal = $("refsModal");
const refsCloseBtn = $("refsCloseBtn");

const IS_LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(window.location.hostname || "");
const initParams = new URLSearchParams(window.location.search);
if (modelSourceSelect) {
  const qsSource = initParams.get("modelSource");
  modelSourceSelect.value = qsSource === "hf" || qsSource === "local" ? qsSource : (IS_LOCAL_HOST ? "local" : "hf");
}
if (hfRepoInput && initParams.get("hfRepo")) {
  hfRepoInput.value = normalizeHfRepo(initParams.get("hfRepo"), DEFAULT_HF_REPO);
}

const MOGE_IN_H = 420;
const MOGE_IN_W = 560;

function log(msg) {
  const ts = new Date().toISOString().split("T")[1].slice(0, 8);
  logBox.textContent += `[${ts}] ${msg}\n`;
  logBox.scrollTop = logBox.scrollHeight;
}

function setStatus(text, kind = "") {
  statusBadge.textContent = text;
  statusBadge.className = kind ? `badge ${kind}` : "badge";
}

function srgbByteToLinear(cU8) {
  const s = cU8 / 255.0;
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

// --- Three.js Dual-Pass Synchronized Renderer ---
const renderer = new THREE.WebGLRenderer({ canvas: sceneCanvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.autoClear = false;

const sceneRgb = new THREE.Scene();
const sceneThermal = new THREE.Scene();

function initSceneLights(sc) {
  sc.add(new THREE.AmbientLight(0xffffff, 2.2));
  const dl = new THREE.DirectionalLight(0xffffff, 0.75);
  dl.position.set(5, 10, 7);
  sc.add(dl);
}
initSceneLights(sceneRgb);
initSceneLights(sceneThermal);

const meshGroupRgb = new THREE.Group();
const meshGroupTh = new THREE.Group();
const frustaGroupRgb = new THREE.Group();
const frustaGroupTh = new THREE.Group();
sceneRgb.add(meshGroupRgb, frustaGroupRgb);
sceneThermal.add(meshGroupTh, frustaGroupTh);

const camera = new THREE.PerspectiveCamera(48, 16 / 9, 0.02, 200.0);
camera.position.set(0.0, 1.4, 4.2);

const controls = new OrbitControls(camera, sceneCanvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0, -2.5);
controls.update();

const state = {
  frames: [], // { id, imgEl, previewUrl, rawTempC }
  splitRatio: 0.5,
  bgMode: "white",
  showFrusta: true,
  animMode: null, // null | 'flyby' | 'circle'
  animT0: 0,
  sceneCenter: new THREE.Vector3(0, 0, -3),
  sceneRadius: 4.0,
  defaultCamPos: new THREE.Vector3(0, 1.4, 4.2),
  lastArtifact: null,
  lastReport: null,
  worker: null,
  workerReqId: 0,
  workerPending: new Map(),
};

function stopAnim() {
  state.animMode = null;
  btnFlyby.classList.remove("active");
  btnCircle.classList.remove("active");
}
controls.addEventListener("start", () => stopAnim());

function applyBackgroundMode(mode) {
  state.bgMode = mode === "dark" ? "dark" : "white";
  const hex = state.bgMode === "white" ? "#ffffff" : "#0f172a";
  renderer.setClearColor(hex, 1);
  viewportWrap.style.background = hex;
  btnBgToggle.textContent = state.bgMode === "white" ? "Bg: White" : "Bg: Dark";
  btnBgToggle.classList.toggle("active", state.bgMode === "white");
}
applyBackgroundMode("white");

function applySplitRatio(r) {
  const clamped = Math.max(0.0, Math.min(1.0, r));
  state.splitRatio = clamped;
  const pct = Math.round(clamped * 100);
  splitSlider.value = String(pct);
  splitDivider.style.left = `${pct}%`;
  splitDivider.style.display = pct > 1 && pct < 99 ? "block" : "none";
  pillLeft.style.opacity = pct >= 12 ? "1" : "0.25";
  pillRight.style.opacity = pct <= 88 ? "1" : "0.25";
  btnSplitRgb.classList.toggle("active", pct >= 99);
  btnSplitHalf.classList.toggle("active", pct > 1 && pct < 99);
  btnSplitTh.classList.toggle("active", pct <= 1);
}
applySplitRatio(0.5);

function resizeViewport() {
  const rect = viewportWrap.getBoundingClientRect();
  const w = Math.max(320, Math.floor(rect.width));
  const h = Math.max(240, Math.floor(rect.height));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resizeViewport);
resizeViewport();

function disposeGroup(g) {
  g.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      mats.forEach((m) => { if (m.map) m.map.dispose(); m.dispose(); });
    }
  });
  g.clear();
}

function animate(nowMs) {
  requestAnimationFrame(animate);
  if (state.animMode) {
    const dt = ((nowMs || performance.now()) - state.animT0) * 0.001;
    const c = state.sceneCenter;
    const R = Math.max(1.8, state.sceneRadius * 1.15);
    if (state.animMode === "flyby") {
      const u = (dt % 10.0) / 10.0;
      const theta = -0.6 + 1.2 * Math.sin(u * Math.PI * 2);
      camera.position.set(c.x + R * Math.sin(theta), c.y + 0.35 * R + 0.25 * R * Math.sin(u * Math.PI), c.z + R * Math.cos(theta));
      controls.target.copy(c);
      applySplitRatio(Math.max(0.0, Math.min(1.0, 1.0 - Math.max(0, (u - 0.2) / 0.6))));
    } else if (state.animMode === "circle") {
      const u = (dt % 14.0) / 14.0;
      const theta = u * Math.PI * 4.0; // 2 laps
      camera.position.set(c.x + R * Math.sin(theta), c.y + 0.42 * R, c.z + R * Math.cos(theta));
      controls.target.copy(c);
      applySplitRatio(u < 0.45 ? 1.0 : u > 0.55 ? 0.0 : 1.0 - (u - 0.45) / 0.10);
    }
  }
  controls.update();

  const size = renderer.getSize(new THREE.Vector2());
  const w = Math.max(1, Math.floor(size.x));
  const h = Math.max(1, Math.floor(size.y));
  const splitX = Math.round(w * state.splitRatio);

  renderer.setScissorTest(true);
  renderer.setViewport(0, 0, w, h);
  renderer.setScissor(0, 0, w, h);
  renderer.clear(true, true, true);

  if (splitX > 0) {
    renderer.setScissor(0, 0, splitX, h);
    renderer.render(sceneRgb, camera);
  }
  if (splitX < w) {
    renderer.setScissor(splitX, 0, w - splitX, h);
    renderer.render(sceneThermal, camera);
  }
  renderer.setScissorTest(false);
}
requestAnimationFrame(animate);

// --- WebGPU & Worker Setup ---
async function probeWebGPU() {
  if (!navigator.gpu) {
    gpuBadge.textContent = "WebGPU Unsupported";
    gpuBadge.className = "badge err";
    return false;
  }
  const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }).catch(() => null);
  if (!ad) {
    gpuBadge.textContent = "No WebGPU Adapter";
    gpuBadge.className = "badge warn";
    return false;
  }
  const desc = ad.info?.description || ad.info?.device || ad.info?.vendor || "WebGPU Adapter";
  gpuBadge.textContent = `WebGPU: ${desc.slice(0, 28)}`;
  gpuBadge.className = "badge ok";
  return true;
}

function getWorker() {
  if (state.worker) return state.worker;
  const w = new Worker("./workers/loopvim_moge_litert_worker.js", { type: "module" });
  w.onmessage = (ev) => {
    const msg = ev.data || {};
    if (msg.type === "progress") {
      if (msg.total > 0) {
        const pct = Math.min(100, Math.round((msg.loaded / msg.total) * 100));
        downloadProgressEl.textContent = `${msg.detail} (${msg.cached ? "cached" : "dl"} ${pct}% | ${(msg.loaded / 1e6).toFixed(1)}/${(msg.total / 1e6).toFixed(1)} MB)`;
      } else {
        downloadProgressEl.textContent = `${msg.detail}`;
      }
      return;
    }
    const pending = state.workerPending.get(msg.id);
    if (!pending) return;
    state.workerPending.delete(msg.id);
    if (msg.ok) pending.resolve(msg.result);
    else pending.reject(new Error(msg.error || "Worker failure"));
  };
  w.onerror = (err) => log(`[WorkerError] ${err.message || err}`);
  state.worker = w;
  return w;
}

function callWorker(type, payload, transfer = []) {
  const w = getWorker();
  const id = ++state.workerReqId;
  return new Promise((resolve, reject) => {
    state.workerPending.set(id, { resolve, reject });
    w.postMessage({ id, type, payload }, transfer);
  });
}

// --- Image Preprocessing & Orientation Handling ---
async function loadImageElement(url) {
  const im = new Image();
  im.crossOrigin = "anonymous";
  await new Promise((res, rej) => {
    im.onload = res;
    im.onerror = rej;
    im.src = url;
  });
  return im;
}

function renderOrientedCanvas(img, targetW, targetH, rotatePortraitCcw) {
  const iw = img.naturalWidth || img.width || targetW;
  const ih = img.naturalHeight || img.height || targetH;
  const srcCanvas = document.createElement("canvas");
  if (rotatePortraitCcw && iw < ih) {
    srcCanvas.width = ih;
    srcCanvas.height = iw;
    const sCtx = srcCanvas.getContext("2d");
    sCtx.translate(0, iw);
    sCtx.rotate(-Math.PI / 2);
    sCtx.drawImage(img, 0, 0);
  } else {
    srcCanvas.width = iw;
    srcCanvas.height = ih;
    srcCanvas.getContext("2d").drawImage(img, 0, 0);
  }

  const dst = document.createElement("canvas");
  dst.width = targetW;
  dst.height = targetH;
  const ctx = dst.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  const sw0 = srcCanvas.width, sh0 = srcCanvas.height;
  const targetAr = targetW / targetH, srcAr = sw0 / Math.max(sh0, 1);
  let sx = 0, sy = 0, sw = sw0, sh = sh0;
  if (Math.abs(srcAr - targetAr) > 1e-3) {
    if (srcAr > targetAr) { sw = Math.round(sh0 * targetAr); sx = Math.floor((sw0 - sw) * 0.5); }
    else { sh = Math.round(sw0 / targetAr); sy = Math.floor((sh0 - sh) * 0.5); }
  }
  ctx.drawImage(srcCanvas, sx, sy, sw, sh, 0, 0, targetW, targetH);
  return ctx.getImageData(0, 0, targetW, targetH).data;
}

function prepareFrameInputs(frameItem, rotatePortraitCcw) {
  const dLoop = renderOrientedCanvas(frameItem.imgEl, SOLV_W, SOLV_H, rotatePortraitCcw);
  const loopNhwc = new Float32Array(SOLV_W * SOLV_H * 3);
  for (let i = 0; i < SOLV_W * SOLV_H; i++) {
    loopNhwc[3 * i] = dLoop[4 * i] / 255.0;
    loopNhwc[3 * i + 1] = dLoop[4 * i + 1] / 255.0;
    loopNhwc[3 * i + 2] = dLoop[4 * i + 2] / 255.0;
  }

  const dMIn = renderOrientedCanvas(frameItem.imgEl, MOGE_IN_W, MOGE_IN_H, rotatePortraitCcw);
  const mogeInNhwc = new Float32Array(MOGE_IN_W * MOGE_IN_H * 3);
  for (let i = 0; i < MOGE_IN_W * MOGE_IN_H; i++) {
    mogeInNhwc[3 * i] = dMIn[4 * i] / 255.0;
    mogeInNhwc[3 * i + 1] = dMIn[4 * i + 1] / 255.0;
    mogeInNhwc[3 * i + 2] = dMIn[4 * i + 2] / 255.0;
  }

  const dMOut = renderOrientedCanvas(frameItem.imgEl, MOGE_OUT_W, MOGE_OUT_H, rotatePortraitCcw);
  const mogeRgbF32 = new Float32Array(MOGE_OUT_W * MOGE_OUT_H * 3);
  const mogeRgbU8 = new Uint8Array(MOGE_OUT_W * MOGE_OUT_H * 3);
  for (let i = 0; i < MOGE_OUT_W * MOGE_OUT_H; i++) {
    const r = dMOut[4 * i], g = dMOut[4 * i + 1], b = dMOut[4 * i + 2];
    mogeRgbU8[3 * i] = r; mogeRgbU8[3 * i + 1] = g; mogeRgbU8[3 * i + 2] = b;
    mogeRgbF32[3 * i] = r / 255.0; mogeRgbF32[3 * i + 1] = g / 255.0; mogeRgbF32[3 * i + 2] = b / 255.0;
  }
  return { loopNhwc, mogeInNhwc, mogeRgbF32, mogeRgbU8 };
}

function renderThumbnails() {
  framesGrid.innerHTML = "";
  for (let i = 0; i < state.frames.length; i++) {
    const f = state.frames[i];
    const div = document.createElement("div");
    div.className = "frame-tile";
    const im = document.createElement("img");
    im.src = f.previewUrl;
    const cap = document.createElement("div");
    cap.className = "frame-cap";
    cap.textContent = `#${i} ${String(f.id).slice(-4)}`;
    div.appendChild(im);
    div.appendChild(cap);
    if (f.rawTempC) {
      const tag = document.createElement("div");
      tag.className = "frame-raw-tag";
      tag.textContent = "RAW";
      div.appendChild(tag);
    }
    framesGrid.appendChild(div);
  }
}

async function loadPreset(presetId) {
  setStatus("Loading preset...", "");
  const resp = await fetch("./sample_frames/sample_manifest.json");
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading sample_manifest.json`);
  const man = await resp.json();
  const preset = man.presets?.[presetId];
  if (!preset) throw new Error(`Unknown preset: ${presetId}`);
  const loaded = [];
  for (const item of preset.frames) {
    const imgEl = await loadImageElement(`./${item.rgb}`);
    let rawTempC = null;
    if (item.raw) {
      const rResp = await fetch(`./${item.raw}`);
      if (rResp.ok) rawTempC = parseRawThermalU16(await rResp.arrayBuffer()).tempC;
    }
    loaded.push({ id: item.id, imgEl, previewUrl: `./${item.rgb}`, rawTempC });
  }
  state.frames = loaded;
  viewModeSelect.value = String(preset.numViews === 16 ? 16 : 4);
  loopStepsSelect.value = String(preset.recommendedR || (preset.numViews === 16 ? 24 : 16));
  rotatePortraitChk.checked = Boolean(preset.rotatePortraitCcw);
  renderThumbnails();
  log(`Loaded preset '${presetId}': ${loaded.length} RGB frames, ${loaded.filter((x) => x.rawTempC).length} HT-203U .raw maps.`);
  setStatus(`Ready (${loaded.length} views)`, "ok");
}

fileUploadInput.addEventListener("change", async (ev) => {
  const files = Array.from(ev.target.files || []);
  if (!files.length) return;
  const imgFiles = files.filter((f) => /\.(png|jpe?g|webp)$/i.test(f.name)).sort((a, b) => a.name.localeCompare(b.name));
  const rawMap = new Map();
  for (const f of files.filter((x) => /\.raw$/i.test(x.name))) {
    const m = f.name.match(/(\d{10,})/) || [f.name, f.name.replace(/\.raw$/i, "")];
    rawMap.set(m[1], parseRawThermalU16(await f.arrayBuffer()).tempC);
  }
  const loaded = [];
  for (let i = 0; i < imgFiles.length; i++) {
    const f = imgFiles[i];
    const url = URL.createObjectURL(f);
    const imgEl = await loadImageElement(url);
    const m = f.name.match(/(\d{10,})/) || [f.name, f.name.replace(/\.[^.]+$/, "")];
    loaded.push({ id: m[1] || `v${i}`, imgEl, previewUrl: url, rawTempC: rawMap.get(m[1]) || null });
  }
  if (loaded.length >= 4) {
    state.frames = loaded;
    viewModeSelect.value = loaded.length >= 16 ? "16" : "4";
    renderThumbnails();
    log(`Loaded ${loaded.length} custom RGB files (${loaded.filter((x) => x.rawTempC).length} paired .raw maps).`);
  } else {
    log("Please select at least 4 RGB frames for LoopViM (S=4 or S=16).");
  }
});

function buildThreeBufferMesh(positions, normals, colorsU8, indices) {
  const geom = new THREE.BufferGeometry();
  const n = positions.length / 3;
  const linCols = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) linCols[i] = srgbByteToLinear(colorsU8[i]);
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(linCols, 3));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  geom.computeBoundingSphere();
  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0.0, side: THREE.DoubleSide });
  return new THREE.Mesh(geom, mat);
}

function addFrusta(group, poseTransforms) {
  const mat = new THREE.LineBasicMaterial({ color: 0x0284c7 });
  for (const tr of poseTransforms) {
    const hw = 0.09, hh = 0.068, zd = 0.14;
    const pts = [[0, 0, 0], [-hw, hh, -zd], [hw, hh, -zd], [hw, -hh, -zd], [-hw, -hh, -zd]].map((p) => {
      const s = Math.min(0.45, Math.max(0.15, tr.sTot * 0.08));
      return new THREE.Vector3(
        s * (tr.Rtot[0][0] * p[0] + tr.Rtot[0][1] * p[1] + tr.Rtot[0][2] * p[2]) + tr.tTot[0],
        s * (tr.Rtot[1][0] * p[0] + tr.Rtot[1][1] * p[1] + tr.Rtot[1][2] * p[2]) + tr.tTot[1],
        s * (tr.Rtot[2][0] * p[0] + tr.Rtot[2][1] * p[1] + tr.Rtot[2][2] * p[2]) + tr.tTot[2]
      );
    });
    const segs = [pts[0], pts[1], pts[0], pts[2], pts[0], pts[3], pts[0], pts[4], pts[1], pts[2], pts[2], pts[3], pts[3], pts[4], pts[4], pts[1]];
    group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(segs), mat));
  }
}

function frameCameraToMeshes(positions) {
  const box = new THREE.Box3();
  for (let i = 0; i < positions.length; i += 30) {
    box.expandByPoint(new THREE.Vector3(positions[i], positions[i + 1], positions[i + 2]));
  }
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3());
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  state.sceneCenter.copy(center);
  state.sceneRadius = Math.max(1.5, Math.min(18.0, sphere.radius));
  state.defaultCamPos.set(center.x, center.y + 0.35 * state.sceneRadius, center.z + 1.25 * state.sceneRadius);
  camera.position.copy(state.defaultCamPos);
  controls.target.copy(center);
  controls.update();
}

async function runReconstruction(overrideOpts = {}) {
  const targetS = Number(overrideOpts.viewMode ?? viewModeSelect.value);
  const numCalls = Number(overrideOpts.steps ?? loopStepsSelect.value);
  const depthMode = overrideOpts.depthModel ?? depthModelSelect.value;
  const useThermal = overrideOpts.enableThermal ?? enableThermalChk.checked;
  const useF3 = overrideOpts.enableF3 ?? enableF3Chk.checked;
  const useThOnly = overrideOpts.enableThOnly ?? enableThOnlyChk.checked;
  const usePanoCrop = overrideOpts.enablePanoCrop ?? enablePanoCropChk.checked;
  const meshStride = Number(overrideOpts.meshStride ?? meshStrideSelect.value);

  if (overrideOpts.depthModel && depthModelSelect) depthModelSelect.value = depthMode;
  if (overrideOpts.viewMode && viewModeSelect) viewModeSelect.value = String(targetS);
  if (overrideOpts.steps && loopStepsSelect) loopStepsSelect.value = String(numCalls);
  if (state.frames.length < targetS) {
    throw new Error(`Loaded ${state.frames.length} frames, but S=${targetS} requires at least ${targetS} frames.`);
  }
  const activeFrames = state.frames.slice(0, targetS);
  runBtn.disabled = true;
  setStatus(`Running LoopViM S=${targetS}, R=${numCalls}...`, "warn");
  const tStart = performance.now();

  try {
    const modelOpts = {
      source: modelSourceSelect.value === "hf" ? "hf" : "local",
      hfRepo: normalizeHfRepo(hfRepoInput.value, DEFAULT_HF_REPO),
      baseUrl: window.location.href,
    };

    const hpUrl = resolveModelUrl("loopvim_host_params", modelOpts);
    const hpBytes = await fetchCachedModelBytes(hpUrl, { cacheName: MODEL_CACHE_NAME });
    const hostParams = JSON.parse(new TextDecoder().decode(hpBytes));
    const stepFile4 = hostParams.step_files?.["4"] || "loopvim_step_4x378x504_int8.tflite";
    const stepFile16 = hostParams.step_files?.["16"] || "loopvim_step_16x378x504_int8.tflite";

    const modelUrls = {
      loopvim_encoder: resolveModelUrl("loopvim_encoder", modelOpts),
      loopvim_step_4: resolveModelUrl("loopvim_step_4", { ...modelOpts, overrideLocalPath: `models/loopvim/${stepFile4}`, overrideHfPath: `litert/loopvim_378x504/${stepFile4}` }),
      loopvim_step_16: resolveModelUrl("loopvim_step_16", { ...modelOpts, overrideLocalPath: `models/loopvim/${stepFile16}`, overrideHfPath: `litert/loopvim_378x504/${stepFile16}` }),
      loopvim_ray_head: resolveModelUrl("loopvim_ray_head", modelOpts),
      loopvim_depth_head: resolveModelUrl("loopvim_depth_head", modelOpts),
      moge3_s0: resolveModelUrl("moge3_s0", modelOpts),
      moge3_s1: resolveModelUrl("moge3_s1", modelOpts),
      moge3_s2: resolveModelUrl("moge3_s2", modelOpts),
      moge3_s3: resolveModelUrl("moge3_s3", modelOpts),
      moge3_stage2: resolveModelUrl("moge3_stage2", modelOpts),
      moge2_vits: resolveModelUrl("moge2_vits", modelOpts),
    };

    const prepped = activeFrames.map((f) => prepareFrameInputs(f, rotatePortraitChk.checked));
    log(`Running LoopViM (${targetS} views, R=${numCalls} steps)...`);
    const lvRes = await callWorker("run_loopvim", {
      framesNhwc: prepped.map((p) => p.loopNhwc),
      hostParams,
      modelUrls,
      numCalls,
      cacheName: MODEL_CACHE_NAME,
    });
    const poseViews = lvRes.views.map((v) => ({
      depth: v.depth,
      conf: v.conf,
      poseEnc: v.poseEnc,
      worldPtsGl: unprojectLoopViMViewGltf(v.depth, v.poseEnc, SOLV_H, SOLV_W),
    }));

    let depthRes;
    if (depthMode === "moge3") {
      log(`Running 5-shard MoGe-3 LiteRT pipeline on ${targetS} views...`);
      depthRes = await callWorker("run_moge3", {
        framesIn420: prepped.map((p) => p.mogeInNhwc),
        framesRgb480: prepped.map((p) => p.mogeRgbF32),
        modelUrls,
        cacheName: MODEL_CACHE_NAME,
      });
    } else {
      log(`Running MoGe-2 ViT-S INT8 LiteRT pipeline on ${targetS} views...`);
      depthRes = await callWorker("run_moge2", {
        framesIn420: prepped.map((p) => p.mogeInNhwc),
        modelUrls,
        cacheName: MODEL_CACHE_NAME,
      });
    }

    const unprojViews = depthRes.outputs.map((o, s) =>
      safeUnprojectMoGeGltf(o.alreadyMetric ? o.pointsCv : o.points, o.normal, o.mask, o.metricScale, prepped[s].mogeRgbU8, MOGE_OUT_H, MOGE_OUT_W, Boolean(o.alreadyMetric))
    );

    log("Fusing multi-view geometry (Greedy Max-Overlap -> Guarded Sim(3) -> 18x24 Grid Warp)...");
    const fusionRes = runMultiViewFusionPanoramic(unprojViews, poseViews);
    const rawTempsAll = useThermal && activeFrames.every((f) => f.rawTempC) ? activeFrames.map((f) => f.rawTempC) : null;
    const fused = fuseDualTierThermalMesh(unprojViews, fusionRes, rawTempsAll, { meshStride, enableF3: useF3, panoCrop: usePanoCrop });

    disposeGroup(meshGroupRgb); disposeGroup(meshGroupTh);
    disposeGroup(frustaGroupRgb); disposeGroup(frustaGroupTh);

    meshGroupRgb.add(buildThreeBufferMesh(fused.positions, fused.normals, fused.colorsRgbU8, fused.indicesRgb));
    const useRightPos = useThOnly && rawTempsAll && fused.thOnlyPositions.length > 0 ? fused.thOnlyPositions : fused.positions;
    const useRightNrm = useThOnly && rawTempsAll && fused.thOnlyNormals.length > 0 ? fused.thOnlyNormals : fused.normals;
    const useRightCol = useThOnly && rawTempsAll && fused.thOnlyColorsU8.length > 0 ? fused.thOnlyColorsU8 : fused.colorsThermalU8;
    const useRightIdx = useThOnly && rawTempsAll && fused.thOnlyIndices.length > 0 ? fused.thOnlyIndices : fused.indicesRgb;
    meshGroupTh.add(buildThreeBufferMesh(useRightPos, useRightNrm, useRightCol, useRightIdx));

    addFrusta(frustaGroupRgb, fusionRes.viewTransforms);
    addFrusta(frustaGroupTh, fusionRes.viewTransforms);
    frustaGroupRgb.visible = state.showFrusta;
    frustaGroupTh.visible = state.showFrusta;
    frameCameraToMeshes(fused.positions);

    const hasThermal = Boolean(rawTempsAll);
    colorbarHud.style.display = hasThermal ? "flex" : "none";
    cbarMax.textContent = `${fused.stats.tHi.toFixed(1)}°C`;
    cbarMin.textContent = `${fused.stats.tLo.toFixed(1)}°C`;
    applySplitRatio(hasThermal ? 0.5 : 1.0);

    const loopMs = Math.round(lvRes.timingsMs.encode + lvRes.timingsMs.step + lvRes.timingsMs.decode);
    $("mTimings").textContent = `${loopMs} ms / ${depthRes.totalMs} ms`;
    $("mFusionCm").textContent = `${fusionRes.stageAMedianCm} / ${fusionRes.stageBMedianCm} / ${fusionRes.stageCMedianCm}`;
    $("mThermalQa").textContent = `${fusionRes.yawSpanDeg}° / ${hasThermal ? fused.stats.coveragePct + "%" : "RGB"}`;
    $("mThermalRange").textContent = hasThermal ? `${fused.stats.medianAbsDt ?? "—"}°C / ${fused.stats.tLo}..${fused.stats.tHi}°C` : "No .raw loaded";
    $("mTriCounts").textContent = `${fused.stats.triCountRgb.toLocaleString()} / ${fused.stats.triCountThOnly.toLocaleString()}`;

    state.lastArtifact = fused;
    state.lastReport = {
      viewMode: targetS,
      loopSteps: numCalls,
      depthModel: depthMode,
      loopvimMs: lvRes.timingsMs,
      depthMs: depthRes.totalMs,
      totalMs: Math.round(performance.now() - tStart),
      fusion: {
        stageAMedianCm: fusionRes.stageAMedianCm,
        stageBMedianCm: fusionRes.stageBMedianCm,
        stageCMedianCm: fusionRes.stageCMedianCm,
        yawSpanDeg: fusionRes.yawSpanDeg,
      },
      thermal: fused.stats,
    };

    dlRgbGlbBtn.disabled = false;
    dlThOnlyGlbBtn.disabled = !hasThermal || fused.thOnlyIndices.length === 0;
    dlPlyBtn.disabled = !hasThermal;
    downloadProgressEl.textContent = "Complete.";
    setStatus(`Done (${state.lastReport.totalMs} ms)`, "ok");
    log(`Complete in ${state.lastReport.totalMs} ms | Yaw=${fusionRes.yawSpanDeg}° | Cov=${fused.stats.coveragePct}% | ThTris=${fused.stats.triCountThOnly}`);
    return state.lastReport;
  } catch (err) {
    setStatus("Error", "err");
    log(`[ERROR] ${err.message || err}`);
    throw err;
  } finally {
    runBtn.disabled = false;
  }
}

function triggerDownload(bytes, filename, mime = "application/octet-stream") {
  const blob = new Blob([bytes], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

loadPresetBtn.addEventListener("click", () => loadPreset(presetSelect.value));
clearCacheBtn.addEventListener("click", async () => {
  await clearModelCache(MODEL_CACHE_NAME);
  downloadProgressEl.textContent = "Cleared browser Cache API.";
  log("Cleared LiteRT Cache API store.");
});
runBtn.addEventListener("click", () => runReconstruction());
splitSlider.addEventListener("input", () => { stopAnim(); applySplitRatio(Number(splitSlider.value) / 100.0); });
btnSplitRgb.addEventListener("click", () => { stopAnim(); applySplitRatio(1.0); });
btnSplitHalf.addEventListener("click", () => { stopAnim(); applySplitRatio(0.5); });
btnSplitTh.addEventListener("click", () => { stopAnim(); applySplitRatio(0.0); });
btnBgToggle.addEventListener("click", () => applyBackgroundMode(state.bgMode === "white" ? "dark" : "white"));
btnFrusta.addEventListener("click", () => {
  state.showFrusta = !state.showFrusta;
  frustaGroupRgb.visible = state.showFrusta;
  frustaGroupTh.visible = state.showFrusta;
  btnFrusta.classList.toggle("active", state.showFrusta);
});
btnResetCam.addEventListener("click", () => {
  stopAnim();
  camera.position.copy(state.defaultCamPos);
  controls.target.copy(state.sceneCenter);
  controls.update();
});
btnFlyby.addEventListener("click", () => {
  const next = state.animMode === "flyby" ? null : "flyby";
  stopAnim();
  if (next) { state.animMode = next; state.animT0 = performance.now(); btnFlyby.classList.add("active"); }
});
btnCircle.addEventListener("click", () => {
  const next = state.animMode === "circle" ? null : "circle";
  stopAnim();
  if (next) { state.animMode = next; state.animT0 = performance.now(); btnCircle.classList.add("active"); }
});

dlRgbGlbBtn.addEventListener("click", () => {
  if (!state.lastArtifact) return;
  const f = state.lastArtifact;
  triggerDownload(exportMeshToGlb(f.positions, f.colorsRgbU8, f.indicesRgb, { nodeName: "LoopViM_RGB", normals: f.normals }), "loopvim_rgb_mesh.glb", "model/gltf-binary");
});
dlThOnlyGlbBtn.addEventListener("click", () => {
  if (!state.lastArtifact) return;
  const f = state.lastArtifact;
  triggerDownload(exportMeshToGlb(f.thOnlyPositions, f.thOnlyColorsU8, f.thOnlyIndices, { nodeName: "LoopViM_ThermalOnly_0pctGrey", normals: f.thOnlyNormals }), "loopvim_thermal_only_mesh.glb", "model/gltf-binary");
});
dlPlyBtn.addEventListener("click", () => {
  if (!state.lastArtifact) return;
  const f = state.lastArtifact;
  triggerDownload(exportRadiometricPly(f.positions, f.colorsThermalU8, f.tempC), "loopvim_radiometric_thermal.ply", "application/octet-stream");
});

function openRefsModal() {
  if (!refsModal) return;
  refsModal.classList.add("open");
  refsModal.setAttribute("aria-hidden", "false");
}
function closeRefsModal() {
  if (!refsModal) return;
  refsModal.classList.remove("open");
  refsModal.setAttribute("aria-hidden", "true");
}
refsBtn?.addEventListener("click", openRefsModal);
refsCloseBtn?.addEventListener("click", closeRefsModal);
refsModal?.addEventListener("click", (ev) => {
  if (ev.target === refsModal) closeRefsModal();
});
window.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && refsModal?.classList.contains("open")) closeRefsModal();
});

window.LOOPVIM_AGENT_API = {
  version: "1.0.0",
  async getSkillMarkdown() {
    const embedded = document.getElementById("loopvim-agent-skill")?.textContent;
    if (embedded && embedded.trim().length > 100) return embedded.trim();
    const resp = await fetch("./SKILL.md");
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading SKILL.md`);
    return await resp.text();
  },
  getState() {
    return {
      modelSource: modelSourceSelect?.value || "hf",
      hfRepo: hfRepoInput?.value || DEFAULT_HF_REPO,
      viewMode: Number(viewModeSelect?.value || 4),
      steps: Number(loopStepsSelect?.value || 16),
      depthModel: depthModelSelect?.value || "moge3",
      frameCount: state.frames.length,
      splitRatio: state.splitRatio,
      bgMode: state.bgMode,
      hasArtifact: Boolean(state.lastArtifact),
    };
  },
  setModelSource(source, hfRepo) {
    if (modelSourceSelect) modelSourceSelect.value = source === "hf" ? "hf" : "local";
    if (hfRepo && hfRepoInput) hfRepoInput.value = normalizeHfRepo(hfRepo, DEFAULT_HF_REPO);
  },
  loadPreset,
  runPipeline: runReconstruction,
  setSplitRatio: applySplitRatio,
  setBackground: applyBackgroundMode,
  exportGlb(kind = "rgb") {
    if (!state.lastArtifact) throw new Error("No reconstruction available yet");
    const f = state.lastArtifact;
    return kind === "thermal_only"
      ? exportMeshToGlb(f.thOnlyPositions, f.thOnlyColorsU8, f.thOnlyIndices, { nodeName: "LoopViM_ThermalOnly_0pctGrey", normals: f.thOnlyNormals })
      : exportMeshToGlb(f.positions, f.colorsRgbU8, f.indicesRgb, { nodeName: "LoopViM_RGB", normals: f.normals });
  },
  exportPly() {
    if (!state.lastArtifact) throw new Error("No reconstruction available yet");
    const f = state.lastArtifact;
    return exportRadiometricPly(f.positions, f.colorsThermalU8, f.tempC);
  },
  getLastReport: () => state.lastReport,
};

(async () => {
  await probeWebGPU();
  const allowedPresets = ["session2_4view", "session2_16view", "today_20261210_4view", "today_20261210_16view"];
  const reqPreset = initParams.get("preset");
  const initPreset = allowedPresets.includes(reqPreset) ? reqPreset : "session2_4view";
  if (presetSelect) presetSelect.value = initPreset;
  await loadPreset(initPreset).catch((e) => log(`[Init] ${e.message}`));
  const qsViews = initParams.get("views");
  if ((qsViews === "4" || qsViews === "16") && viewModeSelect) viewModeSelect.value = qsViews;
  const qsSteps = initParams.get("steps");
  if ((qsSteps === "8" || qsSteps === "16" || qsSteps === "24") && loopStepsSelect) loopStepsSelect.value = qsSteps;
  const qsDepth = initParams.get("depth");
  if ((qsDepth === "moge3" || qsDepth === "moge2") && depthModelSelect) depthModelSelect.value = qsDepth;
  if (initParams.get("autorun") === "1") {
    await runReconstruction().catch((e) => log(`[Autorun] ${e.message}`));
  }
})();
