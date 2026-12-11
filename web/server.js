#!/usr/bin/env node
/**
 * Pure Node.js HTTP Range (206) Server for LoopViM + MoGe-3/2 + HT-203U Thermal WebGPU App.
 * Serves offline LiteRT.js vendor assets, sample RGB+raw captures, and .tflite models with COOP/COEP/CORP headers.
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".tflite": "application/octet-stream",
  ".raw": "application/octet-stream",
  ".bin": "application/octet-stream",
  ".glb": "model/gltf-binary",
  ".ply": "application/octet-stream",
  ".md": "text/markdown; charset=utf-8",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".svg": "image/svg+xml",
};

export async function startWebGpuServer(options = {}) {
  const webDir = path.resolve(options.webDir || __dirname);
  const host = options.host || "127.0.0.1";
  const requestedPort = options.port !== undefined ? Number(options.port) : 8910;

  let closed = false;
  let boundPort = requestedPort;

  const server = http.createServer((req, res) => {
    const parsed = new URL(req.url, `http://${host}:${boundPort || 80}`);
    const pathname = decodeURIComponent(parsed.pathname);

    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type, Range");
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    res.setHeader("Cross-Origin-Resource-Policy", "cross-origin");

    if (req.method === "OPTIONS") {
      res.writeHead(204);
      res.end();
      return;
    }

    if (pathname === "/api/shutdown" && req.method === "POST") {
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      res.end(JSON.stringify({ ok: true, status: "shutting_down" }));
      setImmediate(() => close());
      return;
    }

    let rel = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
    if (rel === "SKILL.md") {
      rel = "skills/loopvim-moge3-webgpu/SKILL.md";
    }
    let target = path.resolve(webDir, rel);
    if (rel === "LICENSE_NOTICES.md" && !fs.existsSync(target)) {
      const rootNotice = path.resolve(webDir, "..", "LICENSE_NOTICES.md");
      if (fs.existsSync(rootNotice)) {
        target = rootNotice;
      }
    }
    const allowedRootNotice = path.resolve(webDir, "..", "LICENSE_NOTICES.md");
    if (!target.startsWith(webDir + path.sep) && target !== webDir && target !== allowedRootNotice) {
      res.writeHead(403, { "Content-Type": "text/plain" });
      res.end("Forbidden");
      return;
    }
    if (!fs.existsSync(target) || !fs.statSync(target).isFile()) {
      res.writeHead(404, { "Content-Type": "text/plain" });
      res.end(`Not found: ${rel}`);
      return;
    }

    const st = fs.statSync(target);
    const ext = path.extname(target).toLowerCase();
    const mime = MIME_TYPES[ext] || "application/octet-stream";
    const range = req.headers.range;

    const extraHeaders = {};
    if (ext === ".md" && parsed.searchParams.get("download") === "1") {
      extraHeaders["Content-Disposition"] = `attachment; filename="${path.basename(target)}"`;
    }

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
        ...extraHeaders,
      });
      if (req.method === "HEAD") return res.end();
      fs.createReadStream(target, { start, end }).pipe(res);
      return;
    }

    res.writeHead(200, {
      "Content-Type": mime,
      "Accept-Ranges": "bytes",
      "Content-Length": st.size,
      "Cache-Control": ext === ".tflite" || ext === ".wasm" ? "public, max-age=3600" : "no-store",
      ...extraHeaders,
    });
    if (req.method === "HEAD") return res.end();
    fs.createReadStream(target).pipe(res);
  });

  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(requestedPort, host, () => {
      boundPort = server.address().port;
      resolve();
    });
  });

  async function close() {
    if (closed) return;
    closed = true;
    await new Promise((resolve) => server.close(() => resolve()));
  }

  return {
    server,
    port: boundPort,
    url: `http://${host}:${boundPort}`,
    webDir,
    close,
  };
}

if (process.argv[1] === __filename) {
  let port = 8910;
  for (let i = 2; i < process.argv.length; i++) {
    if (process.argv[i] === "--port" && process.argv[i + 1]) port = Number(process.argv[++i]);
  }
  const handle = await startWebGpuServer({ port });
  console.log(`[LoopViM WebGPU Server] Serving ${handle.webDir} at ${handle.url}`);
  const shutdown = async () => {
    await handle.close();
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}
