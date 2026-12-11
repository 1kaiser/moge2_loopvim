import * as litert from "../vendor/litertjs/litert_bundle.mjs";
import { MODEL_CACHE_NAME, fetchCachedModelBytes } from "../model_registry.js";
import {
  disambiguateMoGeOutputs,
  rawCoordToMetricPoints,
} from "../thermal_and_geometry.js";

const { loadLiteRt, loadAndCompile, Tensor } = litert;
const CDN_LITERT_WASM_DIR = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";
const IS_LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(self.location?.hostname || "");
let cachedWasmDirUrl = null;
let runtimeLoaded = false;

async function resolveLiteRtWasmDir() {
  if (cachedWasmDirUrl) return cachedWasmDirUrl;
  if (!IS_LOCAL_HOST) {
    cachedWasmDirUrl = CDN_LITERT_WASM_DIR;
    return cachedWasmDirUrl;
  }
  try {
    const localWasmDir = new URL("../vendor/litertjs/wasm/", import.meta.url).href;
    const probe = await fetch(new URL("litert_wasm_internal.js", localWasmDir).href, { method: "HEAD" });
    if (probe.ok) {
      cachedWasmDirUrl = localWasmDir;
      return cachedWasmDirUrl;
    }
  } catch (_) {}
  cachedWasmDirUrl = CDN_LITERT_WASM_DIR;
  return cachedWasmDirUrl;
}

function safeDel(t) {
  try {
    if (t && !t.deleted && typeof t.delete === "function") t.delete();
  } catch (_) {}
}

function safeDelModel(m) {
  try {
    if (m && typeof m.delete === "function") m.delete();
  } catch (_) {}
}

function toTensorArray(outs) {
  if (Array.isArray(outs)) return outs;
  if (outs && typeof outs.moveTo === "function") return [outs];
  return Object.values(outs || {});
}

function postProgress(stage, detail, loaded = 0, total = 0, cached = false) {
  self.postMessage({ type: "progress", stage, detail, loaded, total, cached });
}

async function ensureRuntime() {
  if (runtimeLoaded) return;
  postProgress("litert_wasm", "Loading LiteRT.js WASM runtime in Web Worker...");
  await loadLiteRt(await resolveLiteRtWasmDir());
  runtimeLoaded = true;
}

function resolveInputArg(compiledModel, namedInputs) {
  const keys = Object.keys(namedInputs);
  if (keys.length === 1) return namedInputs[keys[0]];
  const details = typeof compiledModel.getInputDetails === "function" ? compiledModel.getInputDetails() : null;
  if (!Array.isArray(details) || details.length !== keys.length) {
    throw new Error(`Input binding mismatch: expected ${keys.length}, got ${details ? details.length : 0}`);
  }
  const ordered = [];
  for (const d of details) {
    const clean = String(d?.name || "").split(":")[0].replace(/^serving_default_/, "");
    if (!clean || !(clean in namedInputs)) {
      throw new Error(`Missing named input '${clean}' for [${keys.join(",")}]`);
    }
    ordered.push(namedInputs[clean]);
  }
  return ordered;
}

function mapOutputsByName(compiledModel, outsArray, fallbackNames = []) {
  const details = typeof compiledModel.getOutputDetails === "function" ? compiledModel.getOutputDetails() : null;
  const out = {};
  if (Array.isArray(details) && details.length === outsArray.length) {
    for (let i = 0; i < details.length; i++) {
      const clean = String(details[i]?.name || "").split(":")[0].replace(/^serving_default_/, "");
      out[clean || fallbackNames[i] || `out_${i}`] = outsArray[i];
    }
    return out;
  }
  for (let i = 0; i < outsArray.length; i++) {
    out[fallbackNames[i] || `out_${i}`] = outsArray[i];
  }
  return out;
}

async function readGpuTensor(t, trackSet) {
  const mt = typeof t.moveTo === "function" ? await t.moveTo("wasm") : t;
  trackSet.add(mt);
  return mt.toTypedArray().slice();
}

async function loadCompiledGraph(label, url, cacheName) {
  const bytes = await fetchCachedModelBytes(url, {
    cacheName,
    onProgress: ({ loaded, total, cached }) => postProgress("download", label, loaded, total, cached),
  });
  postProgress("compile", `Compiling ${label} (${(bytes.byteLength / 1e6).toFixed(1)} MB) on WebGPU...`);
  return await loadAndCompile(bytes, { accelerator: "webgpu" });
}

async function runLoopViMPipeline({ framesNhwc, hostParams, modelUrls, numCalls = 16, cacheName = MODEL_CACHE_NAME }) {
  await ensureRuntime();
  const S = framesNhwc.length;
  const H = hostParams.H || 378;
  const W = hostParams.W || 504;
  const N_PATCHES = hostParams.n_patches || 972;
  const N_TOKENS = hostParams.n_tokens || 977;
  const DIM = hostParams.embed_dim || 768;
  const MEM_LEN = S * (hostParams.memory_tokens_per_view || 69);

  // Phase 1: Shared per-view encoder
  const x0 = new Float32Array(S * N_TOKENS * DIM);
  const tEnc0 = performance.now();
  let encModel = await loadCompiledGraph("LoopViM Encoder INT8", modelUrls.loopvim_encoder, cacheName);
  try {
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running LoopViM Encoder View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const imgCpu = new Tensor(framesNhwc[s], [1, H, W, 3]);
        td.add(imgCpu);
        const imgGpu = await imgCpu.moveTo("webgpu");
        td.add(imgGpu);
        safeDel(imgCpu);
        const outs = toTensorArray(await encModel.run(resolveInputArg(encModel, { image: imgGpu })));
        outs.forEach((t) => td.add(t));
        safeDel(imgGpu);
        const pf = await readGpuTensor(outs[0], td);
        const baseOff = s * N_TOKENS * DIM;
        const camTok = s === 0 ? hostParams.camera_token_ref : hostParams.camera_token_other;
        for (let c = 0; c < DIM; c++) x0[baseOff + c] = camTok[c];
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < DIM; c++) x0[baseOff + (1 + r) * DIM + c] = hostParams.register_token[r][c];
        }
        x0.set(pf.subarray(0, N_PATCHES * DIM), baseOff + 5 * DIM);
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(encModel);
  }
  const msEncode = Number((performance.now() - tEnc0).toFixed(1));

  // Phase 2: LoopViM Persistent-Memory Step (R steps, GPU-resident tokens + memory)
  const stepKey = S === 16 ? "loopvim_step_16" : "loopvim_step_4";
  let zFinal = null;
  const tStep0 = performance.now();
  let stepModel = await loadCompiledGraph(`LoopViM Step S=${S}`, modelUrls[stepKey], cacheName);
  const tdStep = new Set();
  try {
    const xCpu = new Tensor(x0, [S, N_TOKENS, DIM]);
    tdStep.add(xCpu);
    let tokGpu = await xCpu.moveTo("webgpu");
    tdStep.add(tokGpu);
    safeDel(xCpu);

    const memCpu = new Tensor(new Float32Array(MEM_LEN * DIM), [1, MEM_LEN, DIM]);
    tdStep.add(memCpu);
    let memGpu = await memCpu.moveTo("webgpu");
    tdStep.add(memGpu);
    safeDel(memCpu);

    const ts = [];
    for (let i = 0; i < numCalls; i++) ts.push(numCalls > 1 ? i / (numCalls - 1) : 0.0);

    for (let i = 0; i < numCalls; i++) {
      postProgress("infer", `Running LoopViM Persistent Memory Step ${i + 1}/${numCalls} (S=${S})...`);
      const tpCpu = new Tensor(new Float32Array([ts[i], i + 1 < numCalls ? ts[i + 1] : 1.0]), [1, 2]);
      const uiCpu = new Tensor(new Float32Array([i === 0 ? 1.0 : 0.0]), [1]);
      tdStep.add(tpCpu);
      tdStep.add(uiCpu);
      const tpGpu = await tpCpu.moveTo("webgpu");
      const uiGpu = await uiCpu.moveTo("webgpu");
      tdStep.add(tpGpu);
      tdStep.add(uiGpu);
      safeDel(tpCpu);
      safeDel(uiCpu);

      const outs = toTensorArray(await stepModel.run(resolveInputArg(stepModel, {
        tokens: tokGpu,
        memory: memGpu,
        t_pair: tpGpu,
        use_init: uiGpu,
      })));
      outs.forEach((t) => tdStep.add(t));
      safeDel(tpGpu);
      safeDel(uiGpu);

      const named = mapOutputsByName(stepModel, outs, ["memory_out", "tokens_out"]);
      const tokNext = outs.find((t) => t === named.tokens_out) || outs.find((t) => (t.type?.layout?.dimensions?.[0] || t.shape?.[0]) === S) || outs[1];
      const memNext = outs.find((t) => t === named.memory_out) || outs.find((t) => t !== tokNext) || outs[0];

      tdStep.delete(tokGpu); safeDel(tokGpu);
      tdStep.delete(memGpu); safeDel(memGpu);
      tokGpu = tokNext;
      memGpu = memNext;

      if (i === numCalls - 1) {
        zFinal = await readGpuTensor(tokGpu, tdStep);
      }
    }
  } finally {
    for (const t of tdStep) safeDel(t);
    safeDelModel(stepModel);
  }
  const msStep = Number((performance.now() - tStep0).toFixed(1));

  // Phase 3: Ray Head -> rays [S, 378, 504, 6], pose_enc [S, 9]
  const poses = [];
  const tRay0 = performance.now();
  let rayModel = await loadCompiledGraph("LoopViM Ray Head FP16", modelUrls.loopvim_ray_head, cacheName);
  try {
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running LoopViM Ray Head View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const zCpu = new Tensor(zFinal.slice(s * N_TOKENS * DIM, (s + 1) * N_TOKENS * DIM), [1, N_TOKENS, DIM]);
        td.add(zCpu);
        const zGpu = await zCpu.moveTo("webgpu");
        td.add(zGpu);
        safeDel(zCpu);
        const outs = toTensorArray(await rayModel.run(resolveInputArg(rayModel, { tokens: zGpu })));
        outs.forEach((t) => td.add(t));
        safeDel(zGpu);
        const arrs = [];
        for (const ot of outs) arrs.push(await readGpuTensor(ot, td));
        const poseArr = arrs.find((a) => a.length === 9);
        if (!poseArr) throw new Error("Missing pose_enc[9] from LoopViM Ray Head");
        poses.push(Array.from(poseArr));
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(rayModel);
  }

  // Phase 4: Depth Head -> depth [S, 378, 504], depth_conf [S, 378, 504]
  const views = [];
  let depModel = await loadCompiledGraph("LoopViM Depth Head FP16", modelUrls.loopvim_depth_head, cacheName);
  try {
    const nPix = H * W;
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running LoopViM Depth Head View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const zCpu = new Tensor(zFinal.slice(s * N_TOKENS * DIM, (s + 1) * N_TOKENS * DIM), [1, N_TOKENS, DIM]);
        td.add(zCpu);
        const zGpu = await zCpu.moveTo("webgpu");
        td.add(zGpu);
        safeDel(zCpu);
        const outs = toTensorArray(await depModel.run(resolveInputArg(depModel, { tokens: zGpu })));
        outs.forEach((t) => td.add(t));
        safeDel(zGpu);
        const named = mapOutputsByName(depModel, outs, ["depth", "depth_conf"]);
        const arrs = [];
        for (const ot of outs) arrs.push(await readGpuTensor(ot, td));
        let depArr = named.depth ? arrs[outs.indexOf(named.depth)] : arrs[0];
        let confArr = named.depth_conf ? arrs[outs.indexOf(named.depth_conf)] : arrs[1];
        if (!depArr || depArr.length !== nPix || !confArr || confArr.length !== nPix) {
          throw new Error(`Unexpected LoopViM Depth Head lengths: ${arrs.map((a) => a.length).join(",")}`);
        }
        views.push({ depth: depArr, conf: confArr, poseEnc: poses[s] });
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(depModel);
  }
  const msDecode = Number((performance.now() - tRay0).toFixed(1));
  return { views, timingsMs: { encode: msEncode, step: msStep, decode: msDecode } };
}

function mapTokensProj(outs) {
  let tokens = null, projSum = null;
  for (const t of outs) {
    const dims = t.type?.layout?.dimensions || t.shape || [];
    if (dims.length === 3) tokens = t;
    else if (dims.length === 4) projSum = t;
  }
  if (!tokens || !projSum) throw new Error("Failed to disambiguate MoGe-3 tokens vs proj_sum");
  return { tokens, proj_sum: projSum };
}

async function runMoGe3ShardedPipeline({ framesIn420, framesRgb480, modelUrls, cacheName = MODEL_CACHE_NAME }) {
  await ensureRuntime();
  const S = framesIn420.length;
  const t0 = performance.now();

  let tokArr = new Array(S);
  let projArr = new Array(S);

  // s0_vit_a
  let m0 = await loadCompiledGraph("MoGe-3 S0 ViT-A INT8", modelUrls.moge3_s0, cacheName);
  try {
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running MoGe-3 Stage 1 S0 View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const ic = new Tensor(framesIn420[s], [1, 420, 560, 3]);
        td.add(ic);
        const ig = await ic.moveTo("webgpu");
        td.add(ig);
        safeDel(ic);
        const outs = toTensorArray(await m0.run(resolveInputArg(m0, { image: ig })));
        outs.forEach((t) => td.add(t));
        safeDel(ig);
        const mp = mapTokensProj(outs);
        tokArr[s] = await readGpuTensor(mp.tokens, td);
        projArr[s] = await readGpuTensor(mp.proj_sum, td);
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(m0);
  }

  // s1_vit_b
  let m1 = await loadCompiledGraph("MoGe-3 S1 ViT-B INT8", modelUrls.moge3_s1, cacheName);
  try {
    const tokShape = [1, tokArr[0].length / 1024, 1024];
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running MoGe-3 Stage 1 S1 View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const tc = new Tensor(tokArr[s], tokShape), pc = new Tensor(projArr[s], [1, 30, 40, 1024]);
        td.add(tc); td.add(pc);
        const tg = await tc.moveTo("webgpu"), pg = await pc.moveTo("webgpu");
        td.add(tg); td.add(pg);
        safeDel(tc); safeDel(pc);
        const outs = toTensorArray(await m1.run(resolveInputArg(m1, { tokens: tg, proj_sum: pg })));
        outs.forEach((t) => td.add(t));
        safeDel(tg); safeDel(pg);
        const mp = mapTokensProj(outs);
        tokArr[s] = await readGpuTensor(mp.tokens, td);
        projArr[s] = await readGpuTensor(mp.proj_sum, td);
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(m1);
  }

  // s2_vit_c -> encoder_feature [1,30,40,1026], metric_scale [1]
  const encFeats = new Array(S);
  const scales = new Float32Array(S);
  let m2 = await loadCompiledGraph("MoGe-3 S2 ViT-C INT8", modelUrls.moge3_s2, cacheName);
  try {
    const tokShape = [1, tokArr[0].length / 1024, 1024];
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running MoGe-3 Stage 1 S2 View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const tc = new Tensor(tokArr[s], tokShape), pc = new Tensor(projArr[s], [1, 30, 40, 1024]);
        td.add(tc); td.add(pc);
        const tg = await tc.moveTo("webgpu"), pg = await pc.moveTo("webgpu");
        td.add(tg); td.add(pg);
        safeDel(tc); safeDel(pc);
        const outs = toTensorArray(await m2.run(resolveInputArg(m2, { tokens: tg, proj_sum: pg })));
        outs.forEach((t) => td.add(t));
        safeDel(tg); safeDel(pg);
        tokArr[s] = null; projArr[s] = null;
        for (const ot of outs) {
          const arr = await readGpuTensor(ot, td);
          if (arr.length === 1) scales[s] = arr[0];
          else encFeats[s] = arr;
        }
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(m2);
    tokArr = null; projArr = null;
  }

  // s3_heads -> raw_coord, normal, mask
  const rawCoords = new Array(S), normals = new Array(S), masks = new Array(S);
  let m3 = await loadCompiledGraph("MoGe-3 S3 Heads INT8", modelUrls.moge3_s3, cacheName);
  try {
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running MoGe-3 Stage 1 Heads View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const ec = new Tensor(encFeats[s], [1, 30, 40, 1026]);
        td.add(ec);
        const eg = await ec.moveTo("webgpu");
        td.add(eg);
        safeDel(ec);
        const outs = toTensorArray(await m3.run(resolveInputArg(m3, { encoder_feature: eg })));
        outs.forEach((t) => td.add(t));
        safeDel(eg);
        const arrs = [];
        for (const ot of outs) arrs.push(await readGpuTensor(ot, td));
        const dMap = disambiguateMoGeOutputs(arrs, 480, 640, false);
        rawCoords[s] = arrs[dMap.idxPts];
        normals[s] = arrs[dMap.idxNrm];
        masks[s] = arrs[dMap.idxMask];
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(m3);
  }

  // stage2_distilled_fp16 -> delta_logz
  const outputs = [];
  let m4 = await loadCompiledGraph("MoGe-3 Stage 2 Distilled FP16", modelUrls.moge3_stage2, cacheName);
  try {
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running MoGe-3 Distilled Stage 2 View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const cRgb = new Tensor(framesRgb480[s], [1, 480, 640, 3]);
        const cRc = new Tensor(rawCoords[s], [1, 480, 640, 3]);
        const cNrm = new Tensor(normals[s], [1, 480, 640, 3]);
        const cEnc = new Tensor(encFeats[s], [1, 30, 40, 1026]);
        td.add(cRgb); td.add(cRc); td.add(cNrm); td.add(cEnc);
        const gRgb = await cRgb.moveTo("webgpu");
        const gRc = await cRc.moveTo("webgpu");
        const gNrm = await cNrm.moveTo("webgpu");
        const gEnc = await cEnc.moveTo("webgpu");
        td.add(gRgb); td.add(gRc); td.add(gNrm); td.add(gEnc);
        safeDel(cRgb); safeDel(cRc); safeDel(cNrm); safeDel(cEnc);
        const outs = toTensorArray(await m4.run(resolveInputArg(m4, {
          rgb: gRgb, raw_coord: gRc, normal: gNrm, encoder_feature: gEnc,
        })));
        outs.forEach((t) => td.add(t));
        safeDel(gRgb); safeDel(gRc); safeDel(gNrm); safeDel(gEnc);
        const dlz = await readGpuTensor(outs[0], td);
        const { pointsCv } = rawCoordToMetricPoints(rawCoords[s], dlz, masks[s], scales[s], 480, 640);
        outputs.push({
          pointsCv,
          normal: normals[s],
          mask: masks[s],
          metricScale: Number(scales[s]),
          alreadyMetric: true,
        });
        rawCoords[s] = null; encFeats[s] = null;
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(m4);
  }
  return { outputs, totalMs: Number((performance.now() - t0).toFixed(1)) };
}

async function runMoGe2Pipeline({ framesIn420, modelUrls, cacheName = MODEL_CACHE_NAME }) {
  await ensureRuntime();
  const S = framesIn420.length;
  const outputs = [];
  const t0 = performance.now();
  let model = await loadCompiledGraph("MoGe-2 ViT-S INT8", modelUrls.moge2_vits, cacheName);
  let cachedIdx = null;
  try {
    for (let s = 0; s < S; s++) {
      postProgress("infer", `Running MoGe-2 ViT-S View ${s + 1}/${S}...`);
      const td = new Set();
      try {
        const ic = new Tensor(framesIn420[s], [1, 420, 560, 3]);
        td.add(ic);
        const ig = await ic.moveTo("webgpu");
        td.add(ig);
        safeDel(ic);
        const outs = toTensorArray(await model.run(resolveInputArg(model, { image: ig })));
        outs.forEach((t) => td.add(t));
        safeDel(ig);
        const arrs = [];
        for (const ot of outs) arrs.push(await readGpuTensor(ot, td));
        if (!cachedIdx) cachedIdx = disambiguateMoGeOutputs(arrs, 480, 640, true);
        outputs.push({
          points: arrs[cachedIdx.idxPts],
          normal: arrs[cachedIdx.idxNrm],
          mask: arrs[cachedIdx.idxMask],
          metricScale: Number(arrs[cachedIdx.idxScale][0]),
          alreadyMetric: false,
        });
      } finally {
        for (const t of td) safeDel(t);
      }
    }
  } finally {
    safeDelModel(model);
  }
  return { outputs, totalMs: Number((performance.now() - t0).toFixed(1)) };
}

self.onmessage = async (ev) => {
  const { id, type, payload } = ev.data || {};
  try {
    if (type === "ping") {
      await ensureRuntime();
      self.postMessage({ id, ok: true, result: { ready: true, wasmDir: cachedWasmDirUrl } });
      return;
    }
    if (type === "run_loopvim") {
      const result = await runLoopViMPipeline(payload);
      const transfer = [];
      for (const v of result.views) {
        if (v.depth?.buffer) transfer.push(v.depth.buffer);
        if (v.conf?.buffer) transfer.push(v.conf.buffer);
      }
      self.postMessage({ id, ok: true, result }, transfer);
      return;
    }
    if (type === "run_moge3") {
      const result = await runMoGe3ShardedPipeline(payload);
      const transfer = [];
      for (const o of result.outputs) {
        if (o.pointsCv?.buffer) transfer.push(o.pointsCv.buffer);
        if (o.normal?.buffer) transfer.push(o.normal.buffer);
        if (o.mask?.buffer) transfer.push(o.mask.buffer);
      }
      self.postMessage({ id, ok: true, result }, transfer);
      return;
    }
    if (type === "run_moge2") {
      const result = await runMoGe2Pipeline(payload);
      const transfer = [];
      for (const o of result.outputs) {
        if (o.points?.buffer) transfer.push(o.points.buffer);
        if (o.normal?.buffer) transfer.push(o.normal.buffer);
        if (o.mask?.buffer) transfer.push(o.mask.buffer);
      }
      self.postMessage({ id, ok: true, result }, transfer);
      return;
    }
    throw new Error(`Unknown worker command: ${type}`);
  } catch (err) {
    self.postMessage({ id, ok: false, error: err ? (err.stack || err.message || String(err)) : "Unknown worker error" });
  }
};
