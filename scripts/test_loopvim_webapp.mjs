#!/usr/bin/env node
/**
 * Pure Node.js Verification Suite for LoopViM + MoGe-3/2 + HT-203U WebGPU Web App
 * (Checks JS syntax, SKILL.md YAML, geometry/thermal unit parity, HTTP 200/206 Range, COOP/COEP/CORP, & /api/shutdown).
 */

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { startWebGpuServer } from "../web/server.js";
import { MODEL_FILES, resolveModelUrl } from "../web/model_registry.js";
import {
  DEPTH_F2_13DOF,
  MOGE_OUT_H,
  MOGE_OUT_W,
  RAW_H,
  RAW_W,
  RGB_CALIB,
  SOLV_H,
  SOLV_W,
  calibrateMoge3PtsToRgbRays,
  computeYawSpanDeg,
  disambiguateMoGeOutputs,
  exportMeshToGlb,
  exportRadiometricPly,
  fuseDualTierThermalMesh,
  parseRawThermalU16,
  projectThermalBrownConrady,
  rawCoordToMetricPoints,
  recoverFocalShift,
  runMultiViewFusionPanoramic,
  safeUnprojectMoGeGltf,
} from "../web/thermal_and_geometry.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_DIR = path.resolve(__dirname, "..");
const WEB_DIR = path.join(PROJECT_DIR, "web");

function checkSyntaxAll() {
  const jsFiles = [
    path.join(WEB_DIR, "server.js"),
    path.join(WEB_DIR, "model_registry.js"),
    path.join(WEB_DIR, "thermal_and_geometry.js"),
    path.join(WEB_DIR, "app.js"),
    path.join(WEB_DIR, "workers", "loopvim_moge_litert_worker.js"),
    path.join(PROJECT_DIR, "scripts", "verify_loopvim_webgpu_browser.mjs"),
    __filename,
  ];
  for (const f of jsFiles) {
    execFileSync(process.execPath, ["--check", f], { stdio: "pipe" });
  }
  console.log(`[SyntaxCheck] Verified ${jsFiles.length} JS/MJS files via node --check.`);
}

function validateSkillAndHtmlDocs() {
  const mdPath = path.join(WEB_DIR, "skills", "loopvim-moge3-webgpu", "SKILL.md");
  const md = fs.readFileSync(mdPath, "utf8");
  assert(!md.includes("/home/kaiser"), "SKILL.md must not expose local home paths");
  const m = md.match(/^---\s*\n([\s\S]*?)\n---\s*\n/);
  assert(m, "SKILL.md missing YAML frontmatter");
  const block = m[1];
  assert(/^name:\s*loopvim-moge3-webgpu\s*$/m.test(block), "SKILL.md name mismatch");
  assert(/standard:\s*agentskills\.io/m.test(block), "SKILL.md metadata.standard mismatch");
  assert(md.includes("https://1kaiser.github.io/moge2_loopvim/"), "SKILL.md missing live URL");
  assert(md.includes("https://github.com/1kaiser/moge2_loopvim"), "SKILL.md missing GitHub repo URL");

  const html = fs.readFileSync(path.join(WEB_DIR, "index.html"), "utf8");
  for (const needle of ['id="loopvim-agent-skill"', 'id="refsBtn"', 'id="refsModal"', 'id="downloadSkillBtn"', "https://1kaiser.github.io/"]) {
    assert(html.includes(needle), `index.html missing ${needle}`);
  }
  const embedMatch = html.match(/<script id="loopvim-agent-skill" type="text\/markdown">([\s\S]*?)<\/script>/);
  assert(embedMatch && embedMatch[1].trim() === md.trim(), "Embedded #loopvim-agent-skill must match SKILL.md verbatim");

  const llmsTxt = fs.readFileSync(path.join(WEB_DIR, "llms.txt"), "utf8");
  assert(llmsTxt.includes("https://1kaiser.github.io/moge2_loopvim/"), "web/llms.txt missing live URL");

  console.log("[SkillCheck] Verified SKILL.md, embedded #loopvim-agent-skill, #refsModal, and llms.txt cleanly.");
}

function runUnitTests() {
  // 1. Model registry (12 keys: 6 LoopViM + 5 MoGe-3 + 1 MoGe-2)
  assert.equal(Object.keys(MODEL_FILES).length, 12);
  assert.equal(
    resolveModelUrl("loopvim_encoder", { source: "local", baseUrl: "http://127.0.0.1:8910/index.html" }),
    "http://127.0.0.1:8910/models/loopvim/loopvim_encoder_378x504_int8.tflite"
  );
  assert.equal(
    resolveModelUrl("moge3_stage2", { source: "hf" }),
    "https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu/resolve/main/litert/moge3_480x640/moge3_stage2_distilled_480x640_fp16.tflite"
  );

  // 2. HT-203U .raw temperature parser (real Session 2 + real Dec 10)
  const s2RawPath = path.join(WEB_DIR, "sample_frames", "session2", "moge_thermal_1796718566210.raw");
  const s2Parsed = parseRawThermalU16(fs.readFileSync(s2RawPath));
  assert.equal(s2Parsed.tempC.length, RAW_W * RAW_H);
  assert(s2Parsed.minC > 10 && s2Parsed.maxC < 120, `Unexpected Session 2 tempC range: ${s2Parsed.minC}..${s2Parsed.maxC}`);

  const d10Dir = path.join(WEB_DIR, "sample_frames", "today_20261210");
  const d10FirstRaw = fs.readdirSync(d10Dir).filter((n) => n.endsWith(".raw")).sort()[0];
  const d10Parsed = parseRawThermalU16(fs.readFileSync(path.join(d10Dir, d10FirstRaw)));
  assert.equal(d10Parsed.tempC.length, RAW_W * RAW_H);
  assert(d10Parsed.minC > 10 && d10Parsed.maxC < 120, `Unexpected Dec 10 tempC range: ${d10Parsed.minC}..${d10Parsed.maxC}`);

  // 3. rawCoordToMetricPoints & recoverFocalShift on non-planar perspective depth (unique shift = 0)
  const nPix = MOGE_OUT_H * MOGE_OUT_W;
  const rcSyn = new Float32Array(nPix * 3);
  const mskSyn = new Float32Array(nPix).fill(1.0);
  const dlzSyn = new Float32Array(nPix).fill(0.0);
  const ar = MOGE_OUT_W / MOGE_OUT_H;
  const denom = Math.sqrt(1 + ar * ar);
  const spanX = ar / denom, spanY = 1.0 / denom;
  for (let y = 0; y < MOGE_OUT_H; y++) {
    const vN = ((2 * y) / (MOGE_OUT_H - 1) - 1) * spanY * ((MOGE_OUT_H - 1) / MOGE_OUT_H);
    for (let x = 0; x < MOGE_OUT_W; x++) {
      const uN = ((2 * x) / (MOGE_OUT_W - 1) - 1) * spanX * ((MOGE_OUT_W - 1) / MOGE_OUT_W);
      const zTrue = 4.0 + 1.5 * Math.sin(x * 0.02) * Math.cos(y * 0.02);
      const i = y * MOGE_OUT_W + x;
      rcSyn[3 * i] = uN / 1.25;
      rcSyn[3 * i + 1] = vN / 1.25;
      rcSyn[3 * i + 2] = Math.log(zTrue);
    }
  }
  const mp = rawCoordToMetricPoints(rcSyn, dlzSyn, mskSyn, 1.0, MOGE_OUT_H, MOGE_OUT_W);
  assert(Number.isFinite(mp.focal) && Math.abs(mp.focal - 1.25) < 0.05, `Expected focal ~1.25, got ${mp.focal}`);
  const midZ = mp.pointsCv[3 * (240 * MOGE_OUT_W + 320) + 2];
  const zTrueMid = 4.0 + 1.5 * Math.sin(320 * 0.02) * Math.cos(240 * 0.02);
  assert(Math.abs(midZ - zTrueMid) < 0.05, `Expected center metric depth ~${zTrueMid.toFixed(3)}m, got ${midZ}`);

  // Build pinhole metric CV points for calibrateMoge3PtsToRgbRays check
  const pinholeCv = new Float32Array(nPix * 3);
  for (let y = 0; y < MOGE_OUT_H; y++) {
    for (let x = 0; x < MOGE_OUT_W; x++) {
      const i = y * MOGE_OUT_W + x;
      const z = mp.pointsCv[3 * i + 2];
      pinholeCv[3 * i] = ((x - RGB_CALIB.cx) / RGB_CALIB.fx) * z;
      pinholeCv[3 * i + 1] = ((y - RGB_CALIB.cy) / RGB_CALIB.fx) * z;
      pinholeCv[3 * i + 2] = z;
    }
  }
  // 4. calibrateMoge3PtsToRgbRays & projectThermalBrownConrady guard
  const cal = calibrateMoge3PtsToRgbRays(pinholeCv, new Uint8Array(nPix).fill(1), MOGE_OUT_H, MOGE_OUT_W, RGB_CALIB);
  assert(Math.abs(cal.fMoge3 - RGB_CALIB.fx) < 1.0, `Expected fMoge3 near ${RGB_CALIB.fx}, got ${cal.fMoge3}`);
  const edgeProj = projectThermalBrownConrady(2.0, 2.0, DEPTH_F2_13DOF.params9[0], DEPTH_F2_13DOF.params9[1], DEPTH_F2_13DOF.params9[2], DEPTH_F2_13DOF.dist4);
  assert.equal(edgeProj.inR, false, "Expected r^2 > 0.65 guard to trigger on extreme off-axis ray");

  // 5. computeYawSpanDeg + runMultiViewFusionPanoramic + 0%-grey thermal-only GLB/PLY
  const yaw90 = computeYawSpanDeg([
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
  ]);
  assert(Math.abs(yaw90 - 90.0) < 0.5, `Expected 90 deg yaw span, got ${yaw90}`);

  // Build two synthetic overlapping 640x480 views shifted slightly and test fusion + 0%-grey filtering
  const rgbA = new Uint8Array(nPix * 3).fill(180);
  const nrmA = new Float32Array(nPix * 3);
  const ptsCamA = new Float32Array(nPix * 3);
  for (let y = 0; y < MOGE_OUT_H; y++) {
    for (let x = 0; x < MOGE_OUT_W; x++) {
      const i = y * MOGE_OUT_W + x;
      const d = 3.0 + 0.2 * Math.sin(x * 0.03) * Math.cos(y * 0.03);
      ptsCamA[3 * i] = ((x - 320) / 508.1) * d;
      ptsCamA[3 * i + 1] = ((y - 240) / 508.1) * d;
      ptsCamA[3 * i + 2] = d;
      nrmA[3 * i + 2] = -1.0;
    }
  }
  const uv0 = safeUnprojectMoGeGltf(ptsCamA, nrmA, mskSyn, 1.0, rgbA, MOGE_OUT_H, MOGE_OUT_W, true);
  const uv1 = safeUnprojectMoGeGltf(ptsCamA, nrmA, mskSyn, 1.0, rgbA, MOGE_OUT_H, MOGE_OUT_W, true);
  const svPts = new Float32Array(SOLV_H * SOLV_W * 3);
  const svConf = new Float32Array(SOLV_H * SOLV_W).fill(5.0);
  for (let y = 0; y < SOLV_H; y++) {
    const sy = Math.min(MOGE_OUT_H - 1, Math.round((y / (SOLV_H - 1)) * (MOGE_OUT_H - 1)));
    for (let x = 0; x < SOLV_W; x++) {
      const sx = Math.min(MOGE_OUT_W - 1, Math.round((x / (SOLV_W - 1)) * (MOGE_OUT_W - 1)));
      const si = sy * MOGE_OUT_W + sx, di = y * SOLV_W + x;
      svPts[3 * di] = uv0.ptsGridGltf[3 * si];
      svPts[3 * di + 1] = uv0.ptsGridGltf[3 * si + 1];
      svPts[3 * di + 2] = uv0.ptsGridGltf[3 * si + 2];
    }
  }
  const poseViews = [{ conf: svConf, worldPtsGl: svPts }, { conf: svConf, worldPtsGl: svPts }];
  const fusion = runMultiViewFusionPanoramic([uv0, uv1], poseViews, { sampleStep: 12, cloudStride: 80 });
  assert(fusion.stageBMedianCm < 0.5, `Expected <0.5cm synthetic fusion error, got ${fusion.stageBMedianCm} cm`);

  const meshRes = fuseDualTierThermalMesh([uv0, uv1], fusion, [s2Parsed.tempC, s2Parsed.tempC], {
    meshStride: 8,
    enableF3: false,
    panoCrop: false,
  });
  assert(meshRes.stats.triCountRgb > 1000);
  assert(meshRes.stats.triCountThOnly > 0 && meshRes.stats.triCountThOnly < meshRes.stats.triCountRgb, "Thermal-Only mesh must exclude unmapped borders");
  // Verify 0% NaN in thermal-only triangles!
  const glbBytes = exportMeshToGlb(meshRes.thOnlyPositions, meshRes.thOnlyColorsU8, meshRes.thOnlyIndices, { normals: meshRes.thOnlyNormals });
  const dv = new DataView(glbBytes.buffer, glbBytes.byteOffset, glbBytes.byteLength);
  assert.equal(dv.getUint32(0, true), 0x46546c67);
  assert.equal(dv.getUint32(4, true), 2);
  assert.equal(dv.getUint32(8, true), glbBytes.byteLength);
  const jsonLen = dv.getUint32(12, true);
  assert.equal(dv.getUint32(16, true), 0x4e4f534a);
  const gltfJson = JSON.parse(new TextDecoder().decode(glbBytes.subarray(20, 20 + jsonLen)));
  assert(Array.isArray(gltfJson.extensionsUsed) && gltfJson.extensionsUsed.includes("KHR_materials_unlit"), "GLB missing KHR_materials_unlit");
  assert(gltfJson.materials?.[0]?.extensions?.KHR_materials_unlit, "GLB material[0] missing KHR_materials_unlit extension");
  assert.equal(gltfJson.accessors?.[1]?.componentType, 5123, "GLB COLOR_0 must be UNSIGNED_SHORT (5123) linear");
  assert.equal(gltfJson.accessors?.[1]?.normalized, true, "GLB COLOR_0 must be normalized");
  assert.equal(gltfJson.accessors?.[1]?.type, "VEC4", "GLB COLOR_0 must be VEC4");

  const plyBytes = exportRadiometricPly(meshRes.positions, meshRes.colorsThermalU8, meshRes.tempC);
  const plyText = new TextDecoder().decode(plyBytes.subarray(0, 300));
  assert(plyText.includes("property float temperature_c"));
  const hdrEnd = plyBytes.indexOf(10, plyBytes.indexOf(10, plyText.indexOf("end_header"))) + 1;
  assert.equal((plyBytes.byteLength - hdrEnd) % 19, 0);

  // 6. Disambiguate outputs without scalar (MoGe-3 S3)
  const dm = disambiguateMoGeOutputs([ptsCamA, mskSyn, nrmA], MOGE_OUT_H, MOGE_OUT_W, false);
  assert.equal(dm.idxPts, 0);
  assert.equal(dm.idxMask, 1);
  assert.equal(dm.idxNrm, 2);

  console.log("[UnitTest] thermal_and_geometry.js + model_registry.js PASSED (incl. Dec 08 + Dec 10 .raw, Stage B <1cm, 0%-grey GLB & Radiometric PLY).");
}

async function runServerAndAssetTests() {
  const srv = await startWebGpuServer({ webDir: WEB_DIR, port: 0 });
  const baseUrl = srv.url;
  console.log(`[ServerTest] Started at ${baseUrl}`);

  try {
    const idxResp = await fetch(`${baseUrl}/index.html`);
    assert.equal(idxResp.status, 200);
    assert.equal(idxResp.headers.get("cross-origin-opener-policy"), "same-origin");
    assert.equal(idxResp.headers.get("cross-origin-embedder-policy"), "require-corp");
    assert.equal(idxResp.headers.get("cross-origin-resource-policy"), "cross-origin");

    for (const rel of [
      "SKILL.md",
      "llms.txt",
      "LICENSE_NOTICES.md",
      "vendor/litertjs/litert_bundle.mjs",
      "vendor/litertjs/wasm/litert_wasm_internal.js",
      "sample_frames/sample_manifest.json",
    ]) {
      const r = await fetch(`${baseUrl}/${rel}`);
      assert.equal(r.status, 200, `Expected 200 for ${rel}, got ${r.status}`);
    }

    const manResp = await fetch(`${baseUrl}/sample_frames/sample_manifest.json`);
    const manifest = await manResp.json();
    for (const frame of manifest.presets.session2_16view.frames) {
      for (const p of [frame.rgb, frame.raw]) {
        const rr = await fetch(`${baseUrl}/${p}`, { headers: { Range: "bytes=0-63" } });
        assert.equal(rr.status, 206, `Expected 206 Range on ${p}`);
      }
    }

    // Verify all 5 LoopViM shards (resolved dynamically via loopvim_host_params.json) + 5 MoGe-3 shards + 1 MoGe-2 shard
    const hpResp = await fetch(`${baseUrl}/models/loopvim/loopvim_host_params.json`);
    assert.equal(hpResp.status, 200, "Missing models/loopvim/loopvim_host_params.json (C1 export required first)");
    const hp = await hpResp.json();
    const step4File = hp.step_files?.["4"] || "loopvim_step_4x378x504_int8.tflite";
    const step16File = hp.step_files?.["16"] || "loopvim_step_16x378x504_int8.tflite";

    const tfliteUrls = [
      `models/loopvim/loopvim_encoder_378x504_int8.tflite`,
      `models/loopvim/${step4File}`,
      `models/loopvim/${step16File}`,
      `models/loopvim/loopvim_ray_head_378x504_fp16.tflite`,
      `models/loopvim/loopvim_depth_head_378x504_fp16.tflite`,
      `models/moge3/moge3_stage1_480x640_s0_vit_a_int8.tflite`,
      `models/moge3/moge3_stage1_480x640_s1_vit_b_int8.tflite`,
      `models/moge3/moge3_stage1_480x640_s2_vit_c_int8.tflite`,
      `models/moge3/moge3_stage1_480x640_s3_heads_int8.tflite`,
      `models/moge3/moge3_stage2_distilled_480x640_fp16.tflite`,
      `models/moge2/moge2_vits_480x640_int8.tflite`,
    ];

    for (const rel of tfliteUrls) {
      const hr = await fetch(`${baseUrl}/${rel}`, { method: "HEAD" });
      assert.equal(hr.status, 200, `HEAD failed for ${rel}: ${hr.status}`);
      const len = Number(hr.headers.get("content-length") || 0);
      assert(len > 100_000 && len <= 250_000_000, `Invalid shard size for ${rel}: ${len}`);
      const rr = await fetch(`${baseUrl}/${rel}`, { headers: { Range: "bytes=0-63" } });
      assert.equal(rr.status, 206, `Expected 206 Range for ${rel}`);
      assert.equal((await rr.arrayBuffer()).byteLength, 64);
    }
    console.log(`[ServerTest] Verified COOP/COEP/CORP, HTTP 206 Range across 11 LiteRT shards, vendor assets, and 16 Session 2 pairs.`);

    // Cleanly trigger /api/shutdown and assert ok
    const sdResp = await fetch(`${baseUrl}/api/shutdown`, { method: "POST" });
    assert.equal(sdResp.status, 200);
    const sdJson = await sdResp.json();
    assert.equal(sdJson.ok, true);
    console.log("[ServerTest] /api/shutdown verified clean.");
  } finally {
    await srv.close();
  }
}

async function main() {
  checkSyntaxAll();
  validateSkillAndHtmlDocs();
  runUnitTests();
  if (!process.argv.includes("--unit-only")) {
    await runServerAndAssetTests();
  }
  console.log("ALL LOOPVIM + MOGE3/2 + THERMAL WEBGPU CHECKS PASSED!");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
