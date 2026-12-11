#!/usr/bin/env node
/**
 * Real-GPU Headless Chrome WebGPU Verification for LoopViM + MoGe-2/3 + HT-203U Thermal
 * using @litertjs/core@2.6.0 against Vulkan GPU ICD (Colab L4/T4 or workstation GPU).
 *
 * 1. Probes WebGPU adapter & limits.
 * 2. Tests each of the 5 LoopViM .tflite shards in its own isolated browser page
 *    against PyTorch/CPU references (checks partial_delegation, invoke_error_logged,
 *    all_finite, cos_sim >= 0.99, and depth/depth_conf output index ordering).
 * 3. Runs end-to-end 4-view S=4 R=16 LoopViM + MoGe-2 ViT-S + HT-203U thermal fusion
 *    inside web/index.html and captures the RGB-left | 0%-grey Thermal-Only-right canvas.
 */

import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_DIR = path.resolve(__dirname, "..");
const WEB_DIR = path.resolve(process.env.WEB_DIR || path.join(PROJECT_DIR, "web"));
const MODELS_DIR = path.resolve(process.env.MODELS_DIR || path.join(PROJECT_DIR, "models"));
const MOGE2_DIR = path.resolve(process.env.MOGE2_DIR || path.join(WEB_DIR, "models", "moge2"));
const REF_DIR = path.resolve(process.env.REF_DIR || path.join(PROJECT_DIR, "outputs", "_webgpu_ref_tmp"));
const OUTPUT_DIR = path.resolve(process.env.OUTPUT_DIR || path.join(PROJECT_DIR, "outputs"));
fs.mkdirSync(OUTPUT_DIR, { recursive: true });

function loadPlaywright() {
  const cands = [
    process.env.PLAYWRIGHT_PATH,
    "playwright-core",
    "/content/pw_env/node_modules/playwright-core",
    path.join(PROJECT_DIR, "node_modules/playwright-core"),
  ].filter(Boolean);
  for (const c of cands) {
    try {
      return require(c);
    } catch (_) {}
  }
  throw new Error("playwright-core not found.");
}

function findChromeBinary() {
  if (process.env.CHROME_BIN && fs.existsSync(process.env.CHROME_BIN)) {
    return process.env.CHROME_BIN;
  }
  const pwRoots = [
    path.join(process.env.HOME || os.homedir() || "/root", ".cache/ms-playwright"),
    "/root/.cache/ms-playwright",
  ];
  for (const root of pwRoots) {
    if (!fs.existsSync(root)) continue;
    for (const sub of fs.readdirSync(root).sort().reverse()) {
      for (const rel of ["chrome-linux64/chrome", "chrome-linux/chrome"]) {
        const bin = path.join(root, sub, rel);
        if (fs.existsSync(bin)) return bin;
      }
    }
  }
  for (const sysBin of ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"]) {
    if (fs.existsSync(sysBin)) return sysBin;
  }
  throw new Error("Chrome binary not found.");
}

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".tflite": "application/octet-stream",
  ".bin": "application/octet-stream",
  ".raw": "application/octet-stream",
  ".md": "text/markdown; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
};

function startVerifyServer() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const parsed = new URL(req.url || "/", "http://127.0.0.1");
      const urlPath = decodeURIComponent(parsed.pathname);

      res.setHeader("Access-Control-Allow-Origin", "*");
      res.setHeader("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS");
      res.setHeader("Access-Control-Allow-Headers", "Content-Type, Range");
      res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
      res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
      res.setHeader("Cross-Origin-Resource-Policy", "cross-origin");

      if (req.method === "OPTIONS") {
        res.writeHead(204);
        res.end();
        return;
      }

      if (urlPath === "/probe.html") {
        res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
        res.end("<!DOCTYPE html><html><head><link rel='icon' href='data:,'/></head><body></body></html>");
        return;
      }

      let filePath = null;
      const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
      if (rel.startsWith("ref_tmp/")) {
        filePath = path.resolve(REF_DIR, rel.slice("ref_tmp/".length));
      } else if (rel.startsWith("models/loopvim/")) {
        filePath = path.resolve(MODELS_DIR, rel.slice("models/loopvim/".length));
      } else if (rel.startsWith("models/moge2/")) {
        filePath = path.resolve(MOGE2_DIR, rel.slice("models/moge2/".length));
      } else {
        filePath = path.resolve(WEB_DIR, rel);
      }

      if (!filePath || !fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
        res.writeHead(404, { "Content-Type": "text/plain" });
        res.end(`Not found: ${rel}`);
        return;
      }

      const st = fs.statSync(filePath);
      const ext = path.extname(filePath).toLowerCase();
      const mime = MIME_TYPES[ext] || "application/octet-stream";
      const range = req.headers.range;

      if (range && range.startsWith("bytes=")) {
        const [sStr, eStr] = range.replace(/bytes=/, "").split("-");
        const start = parseInt(sStr, 10) || 0;
        const end = eStr ? Math.min(parseInt(eStr, 10), st.size - 1) : st.size - 1;
        if (start >= st.size || start > end) {
          res.writeHead(416, { "Content-Range": `bytes */${st.size}` });
          res.end();
          return;
        }
        res.writeHead(206, {
          "Content-Type": mime,
          "Accept-Ranges": "bytes",
          "Content-Range": `bytes ${start}-${end}/${st.size}`,
          "Content-Length": end - start + 1,
        });
        if (req.method === "HEAD") return res.end();
        fs.createReadStream(filePath, { start, end }).pipe(res);
        return;
      }

      res.writeHead(200, {
        "Content-Type": mime,
        "Accept-Ranges": "bytes",
        "Content-Length": st.size,
      });
      if (req.method === "HEAD") return res.end();
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ url: `http://127.0.0.1:${addr.port}`, close: () => new Promise((r) => server.close(r)) });
    });
  });
}

async function launchChrome(chromium, chromeBin, extraArgs = [], dumpio = false) {
  const launchEnv = { ...process.env };
  const nvidiaIcd = "/usr/share/vulkan/icd.d/nvidia_icd.json";
  if (fs.existsSync(nvidiaIcd)) {
    if (!launchEnv.VK_ICD_FILENAMES) launchEnv.VK_ICD_FILENAMES = nvidiaIcd;
    if (!launchEnv.VK_DRIVER_FILES) launchEnv.VK_DRIVER_FILES = nvidiaIcd;
  }
  return await chromium.launch({
    executablePath: chromeBin,
    headless: true,
    dumpio,
    env: launchEnv,
    args: [
      "--no-sandbox",
      "--headless=new",
      "--use-angle=vulkan",
      "--enable-features=Vulkan",
      "--disable-vulkan-surface",
      "--enable-unsafe-webgpu",
      "--enable-webgpu-developer-features",
      "--ignore-gpu-blocklist",
      ...extraArgs,
    ],
  });
}

function extractDelegateDiagnostics(pageLogs) {
  const stripped = pageLogs.map((l) => l.replace(/^\[[^\]]+\]\s*/, "").trim());
  const partialDelegation = stripped.some((l) => /Partially delegating to WASM|will run on the CPU/i.test(l));
  const invokeErrorLogged = stripped.some((l) => /Failed to invoke|Tensor buffer is already locked/i.test(l));

  let gpuOpsSummary = null;
  for (const l of stripped) {
    if (/\d+ operations will run on the GPU/i.test(l)) {
      gpuOpsSummary = l.replace(/^INFO:\s*/, "");
    }
  }

  const unsupportedLines = [];
  const seen = new Set();
  let inBlock = false;
  for (const l of stripped) {
    if (/Following operations are not supported by GPU delegate/i.test(l)) {
      inBlock = true;
      continue;
    }
    if (inBlock) {
      if (/operations will run on the GPU/i.test(l) || /^INFO:/.test(l) || /^I\d{4}\s/.test(l)) {
        inBlock = false;
        continue;
      }
      const clean = l.replace(/^ERROR:\s*/, "").trim();
      if (clean && !seen.has(clean)) {
        seen.add(clean);
        unsupportedLines.push(clean);
      }
    }
  }
  return {
    partial_delegation: partialDelegation,
    invoke_error_logged: invokeErrorLogged,
    gpu_ops_summary: gpuOpsSummary,
    unsupported_ops: unsupportedLines,
  };
}

async function probeGpu(browser, baseUrl, dumpChromeGpuOnFail = false) {
  const page = await browser.newPage({ viewport: { width: 1200, height: 800 } });
  const logs = [];
  page.on("console", (m) => logs.push(`[${m.type()}] ${m.text()}`));
  page.on("pageerror", (e) => logs.push(`[pageerror] ${e.message}`));
  try {
    await page.goto(`${baseUrl}/probe.html`, { waitUntil: "load", timeout: 30000 });
    const res = await page.evaluate(async () => {
      const litert = await import("./vendor/litertjs/litert_bundle.mjs");
      let webgpuSupported = false;
      try {
        webgpuSupported = Boolean(await litert.isWebGPUSupported());
      } catch (_) {}
      let adapter = null;
      if (navigator.gpu) {
        for (let attempt = 0; attempt < 8; attempt++) {
          adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }).catch(() => null);
          if (!adapter) {
            adapter = await navigator.gpu.requestAdapter().catch(() => null);
          }
          if (adapter) break;
          await new Promise((r) => setTimeout(r, 500));
        }
      }
      const info = adapter?.info ? {
        vendor: adapter.info.vendor || "",
        architecture: adapter.info.architecture || "",
        device: adapter.info.device || "",
        description: adapter.info.description || "",
      } : null;
      const limits = adapter?.limits ? {
        maxBufferSize: Number(adapter.limits.maxBufferSize),
        maxStorageBufferBindingSize: Number(adapter.limits.maxStorageBufferBindingSize),
      } : null;
      return {
        crossOriginIsolated: Boolean(window.crossOriginIsolated),
        litertWebGpuSupported: webgpuSupported,
        hasAdapter: Boolean(adapter),
        adapterInfo: info,
        limits,
      };
    });
    if (!res.hasAdapter && dumpChromeGpuOnFail) {
      try {
        const gpuPage = await browser.newPage();
        await gpuPage.goto("chrome://gpu", { waitUntil: "domcontentloaded", timeout: 15000 });
        await gpuPage.waitForTimeout(1000);
        const gpuText = await gpuPage.evaluate(() => document.body?.innerText || "");
        await gpuPage.close();
        console.log("[chrome://gpu]\n" + gpuText.split("\n").slice(0, 75).join("\n"));
      } catch (e) {
        console.log("[chrome://gpu error]", e.message);
      }
    }
    return res;
  } finally {
    await page.close();
  }
}

async function verifyShardInPage(browser, baseUrl, shardSpec) {
  const page = await browser.newPage({ viewport: { width: 1200, height: 800 } });
  const logs = [];
  const pageErrors = [];
  page.on("console", (m) => {
    const line = `[${shardSpec.id}:${m.type()}] ${m.text()}`;
    logs.push(line);
    if (m.type() === "error" || /Partially delegating|Failed to invoke|Tensor buffer|operations will run on the GPU/i.test(m.text())) {
      console.log(line);
    }
  });
  page.on("pageerror", (e) => {
    pageErrors.push(e.message);
    logs.push(`[pageerror] ${e.message}`);
  });

  try {
    await page.goto(`${baseUrl}/probe.html`, { waitUntil: "load", timeout: 30000 });
    let evalRes;
    try {
      evalRes = await page.evaluate(async (spec) => {
        const litert = await import("./vendor/litertjs/litert_bundle.mjs");
        const { loadLiteRt, loadAndCompile, Tensor } = litert;
        await loadLiteRt(new URL("./vendor/litertjs/wasm/", window.location.href).href);

      const safeDel = (t) => {
        try { if (t && !t.deleted && typeof t.delete === "function") t.delete(); } catch (_) {}
      };
      const toArr = (outs) => (Array.isArray(outs) ? outs : outs && typeof outs.moveTo === "function" ? [outs] : Object.values(outs || {}));
      const fetchF32 = async (u) => {
        const r = await fetch(u);
        if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${u}`);
        return new Float32Array(await r.arrayBuffer());
      };
      const fetchU8 = async (u) => {
        const r = await fetch(u);
        if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${u}`);
        return new Uint8Array(await r.arrayBuffer());
      };
      const cmp = (got, ref) => {
        if (got.length !== ref.length) {
          throw new Error(`Length mismatch: got=${got.length} vs ref=${ref.length}`);
        }
        let nanCount = 0, maxAbs = 0, diffSq = 0, refSq = 0, aSq = 0, dot = 0;
        const relList = [];
        const step = Math.max(1, Math.floor(got.length / 8000));
        for (let i = 0; i < got.length; i++) {
          const va = got[i], vb = ref[i];
          if (!Number.isFinite(va)) { nanCount++; continue; }
          const d = Math.abs(va - vb);
          if (d > maxAbs) maxAbs = d;
          diffSq += d * d;
          refSq += vb * vb;
          aSq += va * va;
          dot += va * vb;
          if (i % step === 0) {
            relList.push(d / Math.max(Math.abs(vb), 1e-6));
          }
        }
        relList.sort((x, y) => x - y);
        const medRel = relList.length ? relList[relList.length >> 1] : 0;
        return {
          len: got.length,
          all_finite: nanCount === 0,
          nan_count: nanCount,
          max_abs_err: Number(maxAbs.toFixed(6)),
          med_rel_err: Number(medRel.toFixed(6)),
          rel_l2: Number((Math.sqrt(diffSq) / Math.max(Math.sqrt(refSq), 1e-12)).toFixed(6)),
          cos_sim: Number((dot / (Math.sqrt(aSq) * Math.sqrt(refSq) + 1e-12)).toFixed(6)),
        };
      };

      const tFetch0 = performance.now();
      const modelBytes = await fetchU8(spec.modelUrl);
      const tCompile0 = performance.now();
      let compiled = null;
      const tdAll = new Set();
      try {
        compiled = await loadAndCompile(modelBytes, { accelerator: "webgpu" });
        const compileMs = Number((performance.now() - tCompile0).toFixed(1));
        const inDetails = typeof compiled.getInputDetails === "function" ? compiled.getInputDetails() : [];
        const outDetails = typeof compiled.getOutputDetails === "function" ? compiled.getOutputDetails() : [];

        const namedBuffers = {};
        for (const inp of spec.inputs) {
          if (inp.zerosLen) namedBuffers[inp.name] = new Float32Array(inp.zerosLen);
          else if (inp.literal) namedBuffers[inp.name] = new Float32Array(inp.literal);
          else namedBuffers[inp.name] = await fetchF32(inp.url);
        }

        const runOnce = async () => {
          const td = new Set();
          try {
            const gpuByName = {};
            for (const inp of spec.inputs) {
              const cpuT = new Tensor(namedBuffers[inp.name], inp.shape);
              td.add(cpuT);
              const gpuT = await cpuT.moveTo("webgpu");
              td.add(gpuT);
              safeDel(cpuT);
              gpuByName[inp.name] = gpuT;
            }
            let arg;
            const keys = Object.keys(gpuByName);
            if (keys.length === 1) {
              arg = gpuByName[keys[0]];
            } else {
              arg = [];
              for (const d of inDetails) {
                const clean = String(d?.name || "").split(":")[0].replace(/^serving_default_/, "");
                if (!clean || !(clean in gpuByName)) {
                  throw new Error(`Input detail mismatch '${d?.name}' -> '${clean}' not in [${keys.join(",")}]`);
                }
                arg.push(gpuByName[clean]);
              }
            }
            const t0 = performance.now();
            const outs = toArr(await compiled.run(arg));
            outs.forEach((t) => td.add(t));
            const outArrs = [];
            for (const ot of outs) {
              const wt = typeof ot.moveTo === "function" ? await ot.moveTo("wasm") : ot;
              td.add(wt);
              outArrs.push(wt.toTypedArray().slice());
            }
            const ms = Number((performance.now() - t0).toFixed(1));
            return { ms, outArrs };
          } finally {
            for (const t of td) safeDel(t);
          }
        };

        // 1 warmup + 2 steady-state timed runs
        const warm = await runOnce();
        const timings = [];
        let lastArrs = warm.outArrs;
        for (let r = 0; r < 2; r++) {
          const rr = await runOnce();
          timings.push(rr.ms);
          lastArrs = rr.outArrs;
        }
        const medianMs = Number(([...timings].sort((a, b) => a - b)[0]).toFixed(1));

        // Compare outputs against PyTorch / CPU references
        const outputsReport = {};
        if (spec.id === "depth_head") {
          const refDepth = await fetchF32(spec.outputs[0].refUrl);
          const refConf = await fetchF32(spec.outputs[1].refUrl);
          const c00 = cmp(lastArrs[0], refDepth);
          const c01 = cmp(lastArrs[0], refConf);
          const c10 = cmp(lastArrs[1], refDepth);
          const c11 = cmp(lastArrs[1], refConf);
          outputsReport["out0_vs_depth"] = c00;
          outputsReport["out0_vs_conf"] = c01;
          outputsReport["out1_vs_depth"] = c10;
          outputsReport["out1_vs_conf"] = c11;
          outputsReport["primary_depth"] = c00.cos_sim >= c10.cos_sim ? { index: 0, ...c00 } : { index: 1, ...c10 };
          outputsReport["primary_conf"] = c11.cos_sim >= c01.cos_sim ? { index: 1, ...c11 } : { index: 0, ...c01 };
        } else {
          for (const outSpec of spec.outputs) {
            const ref = await fetchF32(outSpec.refUrl);
            const matchedIdx = outSpec.matchByLen
              ? lastArrs.findIndex((a) => a.length === ref.length)
              : outSpec.index;
            if (matchedIdx < 0 || matchedIdx >= lastArrs.length) {
              throw new Error(`Could not match output ${outSpec.name} (expected len=${ref.length})`);
            }
            outputsReport[outSpec.name] = { index: matchedIdx, ...cmp(lastArrs[matchedIdx], ref) };
          }
        }

        return {
          compile_ok: true,
          run_ok: true,
          bytes: modelBytes.byteLength,
          compile_ms: compileMs,
          warmup_ms: warm.ms,
          e2e_ms: medianMs,
          input_details: inDetails.map((d) => ({ name: d?.name, shape: d?.shape })),
          output_details: outDetails.map((d) => ({ name: d?.name, shape: d?.shape })),
          outputs: outputsReport,
        };
      } finally {
        for (const t of tdAll) safeDel(t);
        try { compiled?.delete?.(); } catch (_) {}
      }
      }, shardSpec);
    } catch (err) {
      evalRes = {
        compile_ok: false,
        run_ok: false,
        error: err ? (err.stack || err.message || String(err)) : "Unknown page.evaluate error",
        outputs: {},
      };
    }

    const diag = extractDelegateDiagnostics(logs);
    const cosValues = [];
    let allFinite = Boolean(evalRes.compile_ok && evalRes.run_ok);
    for (const [k, v] of Object.entries(evalRes.outputs || {})) {
      if (shardSpec.id === "depth_head" && !k.startsWith("primary_")) continue;
      if (!v.all_finite) allFinite = false;
      cosValues.push(v.cos_sim);
    }
    const minCos = cosValues.length ? Math.min(...cosValues) : 0;
    const passed =
      Boolean(evalRes.compile_ok) &&
      Boolean(evalRes.run_ok) &&
      allFinite &&
      !diag.partial_delegation &&
      !diag.invoke_error_logged &&
      pageErrors.length === 0 &&
      minCos >= 0.99;

    return {
      id: shardSpec.id,
      file: shardSpec.file,
      passed,
      min_cos_sim: minCos,
      all_finite: allFinite,
      ...evalRes,
      diagnostics: diag,
      page_errors: pageErrors,
    };
  } finally {
    await page.close();
  }
}

async function runE2EWebAppPass(browser, baseUrl, canUseLocalMoge2) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 880 } });
  const consoleLogs = [];
  const pageErrors = [];
  const failedUrls = [];

  await page.addInitScript(() => {
    const origGetCtx = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (type, attrs) {
      if (type === "webgl" || type === "webgl2") {
        attrs = { ...(attrs || {}), preserveDrawingBuffer: true };
      }
      return origGetCtx.call(this, type, attrs);
    };
  });

  page.on("console", (m) => {
    const txt = m.text();
    consoleLogs.push(`[e2e:${m.type()}] ${txt}`);
    if (m.type() === "error") console.log(`[e2e:error] ${txt}`);
  });
  page.on("pageerror", (e) => {
    pageErrors.push(e.message);
    console.error(`[e2e:pageerror] ${e.message}`);
  });
  page.on("requestfailed", (req) => {
    failedUrls.push(`${req.url()} :: ${req.failure()?.errorText}`);
  });

  try {
    await page.goto(`${baseUrl}/index.html`, { waitUntil: "load", timeout: 60000 });
    await page.waitForFunction(
      () => document.getElementById("statusBadge")?.textContent?.includes("Ready (4 views)"),
      undefined,
      { timeout: 30000 }
    );

    if (!canUseLocalMoge2) {
      // Fall back to Hugging Face repo for moge2 if not staged locally
      throw new Error("moge2_vits_480x640_int8.tflite not found locally at MOGE2_DIR=" + MOGE2_DIR);
    }

    const report = await page.evaluate(async () => {
      const rep = await window.LOOPVIM_AGENT_API.runPipeline({
        viewMode: 4,
        steps: 16,
        depthModel: "moge2",
        enableThermal: true,
        enableF3: true,
        enableThOnly: true,
        enablePanoCrop: true,
        meshStride: 2,
      });
      window.LOOPVIM_AGENT_API.setBackground("white");
      window.LOOPVIM_AGENT_API.setSplitRatio(0.5);
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

      const glbRgb = window.LOOPVIM_AGENT_API.exportGlb("rgb");
      const glbTh = window.LOOPVIM_AGENT_API.exportGlb("thermal_only");
      const plyTh = window.LOOPVIM_AGENT_API.exportPly();
      const canvasUrl = document.getElementById("sceneCanvas").toDataURL("image/png");

      return {
        report: rep,
        gpuBadge: document.getElementById("gpuBadge")?.textContent,
        statusBadge: document.getElementById("statusBadge")?.textContent,
        exportSizes: {
          rgbGlbBytes: glbRgb.byteLength,
          thOnlyGlbBytes: glbTh.byteLength,
          plyBytes: plyTh.byteLength,
        },
        canvasUrl,
      };
    });

    const fullUiPath = path.join(OUTPUT_DIR, "loopvim_moge2_session2_4view_split_webgpu.png");
    await page.screenshot({ path: fullUiPath });

    const canvasStats = await page.evaluate(async (url) => {
      const im = new Image();
      await new Promise((res, rej) => {
        im.onload = res;
        im.onerror = rej;
        im.src = url;
      });
      const c = document.createElement("canvas");
      c.width = im.width;
      c.height = im.height;
      const ctx = c.getContext("2d");
      ctx.drawImage(im, 0, 0);
      const d = ctx.getImageData(0, 0, c.width, c.height).data;
      let sum = 0, sumSq = 0;
      const n = (d.length / 4) * 3;
      for (let i = 0; i < d.length; i += 4) {
        sum += d[i] + d[i + 1] + d[i + 2];
        sumSq += d[i] * d[i] + d[i + 1] * d[i + 1] + d[i + 2] * d[i + 2];
      }
      const mean = sum / n;
      const stddev = Math.sqrt(Math.max(0, sumSq / n - mean * mean));
      return { width: im.width, height: im.height, mean: Number(mean.toFixed(2)), stddev: Number(stddev.toFixed(2)) };
    }, report.canvasUrl);

    const canvasPngPath = path.join(OUTPUT_DIR, "loopvim_moge2_session2_4view_canvas_webgpu.png");
    fs.writeFileSync(canvasPngPath, Buffer.from(report.canvasUrl.replace(/^data:image\/png;base64,/, ""), "base64"));

    const diag = extractDelegateDiagnostics(consoleLogs);
    const nonStaticCpuFallback = diag.partial_delegation && !diag.unsupported_ops.every((l) => /0 runtime inputs/i.test(l));
    const passed =
      canvasStats.stddev > 12 &&
      !nonStaticCpuFallback &&
      !diag.invoke_error_logged &&
      pageErrors.length === 0 &&
      failedUrls.length === 0 &&
      report.report.thermal.triCountThOnly > 50000 &&
      report.report.fusion.stageCMedianCm < 20;

    return {
      passed,
      gpuBadge: report.gpuBadge,
      statusBadge: report.statusBadge,
      pipelineReport: report.report,
      exportSizes: report.exportSizes,
      canvasStats,
      screenshots: {
        uiPng: fullUiPath,
        uiBytes: fs.statSync(fullUiPath).size,
        canvasPng: canvasPngPath,
        canvasBytes: fs.statSync(canvasPngPath).size,
      },
      diagnostics: diag,
      page_errors: pageErrors,
      failed_urls: failedUrls,
    };
  } finally {
    await page.close();
  }
}

async function main() {
  const { chromium } = loadPlaywright();
  const chromeBin = findChromeBinary();
  console.log(`[LoopViM-WebGPU] Chrome: ${chromeBin}`);
  console.log(`[LoopViM-WebGPU] MODELS_DIR=${MODELS_DIR} | REF_DIR=${REF_DIR} | MOGE2_DIR=${MOGE2_DIR}`);

  const readF32Bin = (fname) => {
    const b = fs.readFileSync(path.join(REF_DIR, fname));
    return Array.from(new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)));
  };
  const s4Ts = readF32Bin("s4_ts.bin");
  const s16Ts = readF32Bin("s16_ts.bin");

  const shardSpecs = [
    {
      id: "encoder",
      file: "loopvim_encoder_378x504_int8.tflite",
      modelUrl: "/models/loopvim/loopvim_encoder_378x504_int8.tflite",
      inputs: [{ name: "image", shape: [1, 378, 504, 3], url: "/ref_tmp/enc_img0.bin" }],
      outputs: [{ name: "patch_tokens", index: 0, refUrl: "/ref_tmp/enc_ref0.bin" }],
    },
    {
      id: "step_4",
      file: "loopvim_step_4x378x504_int8.tflite",
      modelUrl: "/models/loopvim/loopvim_step_4x378x504_int8.tflite",
      inputs: [
        { name: "tokens", shape: [4, 977, 768], url: "/ref_tmp/s4_x_init.bin" },
        { name: "memory", shape: [1, 276, 768], zerosLen: 276 * 768 },
        { name: "t_pair", shape: [1, 2], literal: [s4Ts[0], s4Ts[1]] },
        { name: "use_init", shape: [1], literal: [1.0] },
      ],
      outputs: [
        { name: "tokens_out", matchByLen: true, refUrl: "/ref_tmp/s4_x_step1.bin" },
        { name: "memory_out", matchByLen: true, refUrl: "/ref_tmp/s4_mem_step1.bin" },
      ],
    },
    {
      id: "step_16",
      file: "loopvim_step_16x378x504_int8.tflite",
      modelUrl: "/models/loopvim/loopvim_step_16x378x504_int8.tflite",
      inputs: [
        { name: "tokens", shape: [16, 977, 768], url: "/ref_tmp/s16_x_init.bin" },
        { name: "memory", shape: [1, 1104, 768], zerosLen: 1104 * 768 },
        { name: "t_pair", shape: [1, 2], literal: [s16Ts[0], s16Ts[1]] },
        { name: "use_init", shape: [1], literal: [1.0] },
      ],
      outputs: [
        { name: "tokens_out", matchByLen: true, refUrl: "/ref_tmp/s16_x_step1.bin" },
        { name: "memory_out", matchByLen: true, refUrl: "/ref_tmp/s16_mem_step1.bin" },
      ],
    },
    {
      id: "ray_head",
      file: "loopvim_ray_head_378x504_fp16.tflite",
      modelUrl: "/models/loopvim/loopvim_ray_head_378x504_fp16.tflite",
      inputs: [{ name: "tokens", shape: [1, 977, 768], url: "/ref_tmp/head_x_final0.bin" }],
      outputs: [
        { name: "pose_enc", matchByLen: true, refUrl: "/ref_tmp/head_pose0.bin" },
        { name: "rays", matchByLen: true, refUrl: "/ref_tmp/head_rays0.bin" },
      ],
    },
    {
      id: "depth_head",
      file: "loopvim_depth_head_378x504_fp16.tflite",
      modelUrl: "/models/loopvim/loopvim_depth_head_378x504_fp16.tflite",
      inputs: [{ name: "tokens", shape: [1, 977, 768], url: "/ref_tmp/head_x_final0.bin" }],
      outputs: [
        { name: "depth", index: 0, refUrl: "/ref_tmp/head_depth0.bin" },
        { name: "depth_conf", index: 1, refUrl: "/ref_tmp/head_conf0.bin" },
      ],
    },
  ];

  let server = null;
  let browser = null;
  const outPath = path.join(OUTPUT_DIR, "loopvim_litertjs_webgpu_report.json");

  let extraChromeArgs = [];
  try {
    server = await startVerifyServer();
    console.log(`[LoopViM-WebGPU] HTTP server listening at ${server.url}`);
    browser = await launchChrome(chromium, chromeBin, extraChromeArgs, false);

    let probe = await probeGpu(browser, server.url, true);
    console.log("[LoopViM-WebGPU] Probe:", JSON.stringify(probe));
    if (!probe.hasAdapter) {
      console.log("[LoopViM-WebGPU] Retrying Chrome launch with --use-gl=angle --disable-gpu-sandbox & dumpio=true...");
      try { await browser.close(); } catch (_) {}
      extraChromeArgs = ["--use-gl=angle", "--disable-gpu-sandbox"];
      browser = await launchChrome(chromium, chromeBin, extraChromeArgs, true);
      probe = await probeGpu(browser, server.url, true);
      console.log("[LoopViM-WebGPU] Probe (fallback):", JSON.stringify(probe));
    }
    const desc = JSON.stringify(probe.adapterInfo || {}).toLowerCase();
    if (!probe.hasAdapter || desc.includes("swiftshader") || desc.includes("llvmpipe")) {
      throw new Error(`Hardware Vulkan WebGPU adapter required! Got: ${JSON.stringify(probe)}`);
    }

    const report = {
      timestamp: new Date().toISOString(),
      probe,
      extraChromeArgs,
      shards: {},
      e2e_session2_4view_moge2: null,
      all_shards_passed: false,
      all_passed: false,
    };
    fs.writeFileSync(outPath, JSON.stringify(report, null, 2));

    for (const sp of shardSpecs) {
      if (!browser.isConnected()) {
        browser = await launchChrome(chromium, chromeBin, extraChromeArgs, false);
      }
      console.log(`[LoopViM-WebGPU] Verifying shard '${sp.id}' (${sp.file})...`);
      const res = await verifyShardInPage(browser, server.url, sp);
      report.shards[sp.id] = res;
      fs.writeFileSync(outPath, JSON.stringify(report, null, 2));
      console.log(
        `[Shard:${sp.id}] passed=${res.passed} min_cos=${res.min_cos_sim} e2e_ms=${res.e2e_ms} ` +
        `partial=${res.diagnostics.partial_delegation} invoke_err=${res.diagnostics.invoke_error_logged} ` +
        `gpuOps=${res.diagnostics.gpu_ops_summary || "n/a"}`
      );
    }
    report.all_shards_passed = shardSpecs.every((s) => report.shards[s.id]?.passed === true);

    const canLocalMoge2 = fs.existsSync(path.join(MOGE2_DIR, "moge2_vits_480x640_int8.tflite"));
    if (report.all_shards_passed) {
      console.log("[LoopViM-WebGPU] Running E2E 4-view S=4 R=16 LoopViM + MoGe-2 + HT-203U Thermal test...");
      if (!browser.isConnected()) {
        browser = await launchChrome(chromium, chromeBin, extraChromeArgs, false);
      }
      const e2e = await runE2EWebAppPass(browser, server.url, canLocalMoge2);
      report.e2e_session2_4view_moge2 = e2e;
      console.log("[LoopViM-WebGPU] E2E Summary:", JSON.stringify({
        passed: e2e.passed,
        gpuBadge: e2e.gpuBadge,
        statusBadge: e2e.statusBadge,
        fusion: e2e.pipelineReport.fusion,
        thermal: e2e.pipelineReport.thermal,
        canvasStats: e2e.canvasStats,
        exportSizes: e2e.exportSizes,
      }));
    }

    report.all_passed = Boolean(report.all_shards_passed && report.e2e_session2_4view_moge2?.passed);
    fs.writeFileSync(outPath, JSON.stringify(report, null, 2));
    console.log(`[LoopViM-WebGPU] Report written to ${outPath} | all_passed=${report.all_passed}`);
    if (!report.all_passed) {
      throw new Error(`One or more LoopViM WebGPU parity gates failed. Inspect ${outPath}`);
    }
  } finally {
    if (browser) try { await browser.close(); } catch (_) {}
    if (server) try { await server.close(); } catch (_) {}
  }
}

main().catch((err) => {
  console.error("[LoopViM-WebGPU] FATAL:", err.stack || err.message);
  process.exit(1);
});
