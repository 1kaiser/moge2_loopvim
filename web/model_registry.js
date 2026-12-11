export const DEFAULT_HF_REPO = "1kaiser/loopvim-moge3-thermal-webgpu";
export const DEFAULT_MOGE_HF_REPO = "1kaiser/solv3r-moge-depthpro2-webgpu";
export const MODEL_CACHE_NAME = "loopvim-moge3-models-v1";

export const MODEL_FILES = {
  loopvim_host_params: {
    localPath: "models/loopvim/loopvim_host_params.json",
    hfPath: "litert/loopvim_378x504/loopvim_host_params.json",
    approxMb: 0.1,
    runtime: "json",
    defaultRepo: DEFAULT_HF_REPO,
  },
  loopvim_encoder: {
    localPath: "models/loopvim/loopvim_encoder_378x504_int8.tflite",
    hfPath: "litert/loopvim_378x504/loopvim_encoder_378x504_int8.tflite",
    approxMb: 89.88,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_HF_REPO,
  },
  loopvim_step_4: {
    localPath: "models/loopvim/loopvim_step_4x378x504_int8.tflite",
    hfPath: "litert/loopvim_378x504/loopvim_step_4x378x504_int8.tflite",
    approxMb: 17.52,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_HF_REPO,
  },
  loopvim_step_16: {
    localPath: "models/loopvim/loopvim_step_16x378x504_int8.tflite",
    hfPath: "litert/loopvim_378x504/loopvim_step_16x378x504_int8.tflite",
    approxMb: 32.46,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_HF_REPO,
  },
  loopvim_ray_head: {
    localPath: "models/loopvim/loopvim_ray_head_378x504_fp16.tflite",
    hfPath: "litert/loopvim_378x504/loopvim_ray_head_378x504_fp16.tflite",
    approxMb: 9.48,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_HF_REPO,
  },
  loopvim_depth_head: {
    localPath: "models/loopvim/loopvim_depth_head_378x504_fp16.tflite",
    hfPath: "litert/loopvim_378x504/loopvim_depth_head_378x504_fp16.tflite",
    approxMb: 23.99,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_HF_REPO,
  },
  moge3_s0: {
    localPath: "models/moge3/moge3_stage1_480x640_s0_vit_a_int8.tflite",
    hfPath: "litert/moge3_480x640/moge3_stage1_480x640_s0_vit_a_int8.tflite",
    approxMb: 108.5,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_MOGE_HF_REPO,
  },
  moge3_s1: {
    localPath: "models/moge3/moge3_stage1_480x640_s1_vit_b_int8.tflite",
    hfPath: "litert/moge3_480x640/moge3_stage1_480x640_s1_vit_b_int8.tflite",
    approxMb: 103.0,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_MOGE_HF_REPO,
  },
  moge3_s2: {
    localPath: "models/moge3/moge3_stage1_480x640_s2_vit_c_int8.tflite",
    hfPath: "litert/moge3_480x640/moge3_stage1_480x640_s2_vit_c_int8.tflite",
    approxMb: 106.2,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_MOGE_HF_REPO,
  },
  moge3_s3: {
    localPath: "models/moge3/moge3_stage1_480x640_s3_heads_int8.tflite",
    hfPath: "litert/moge3_480x640/moge3_stage1_480x640_s3_heads_int8.tflite",
    approxMb: 94.3,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_MOGE_HF_REPO,
  },
  moge3_stage2: {
    localPath: "models/moge3/moge3_stage2_distilled_480x640_fp16.tflite",
    hfPath: "litert/moge3_480x640/moge3_stage2_distilled_480x640_fp16.tflite",
    approxMb: 20.2,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_MOGE_HF_REPO,
  },
  moge2_vits: {
    localPath: "models/moge2/moge2_vits_480x640_int8.tflite",
    hfPath: "litert/moge2_480x640/moge2_vits_480x640_int8.tflite",
    approxMb: 40.7,
    runtime: "litert-webgpu",
    defaultRepo: DEFAULT_MOGE_HF_REPO,
  },
};

export function normalizeHfRepo(hfRepo, fallback = DEFAULT_HF_REPO) {
  const clean = String(hfRepo || fallback)
    .trim()
    .replace(/^https?:\/\/huggingface\.co\//, "")
    .replace(/^\/+|\/+$/g, "");
  return clean || fallback;
}

export function resolveModelUrl(key, opts = {}) {
  const entry = MODEL_FILES[key];
  if (!entry) throw new Error(`Unknown model registry key: ${key}`);
  const localPath = opts.overrideLocalPath || entry.localPath;
  const hfPath = opts.overrideHfPath || entry.hfPath;
  const source = opts.source === "hf" ? "hf" : "local";
  if (source === "hf") {
    const repo = normalizeHfRepo(
      entry.defaultRepo === DEFAULT_MOGE_HF_REPO ? (opts.mogeHfRepo || entry.defaultRepo) : (opts.hfRepo || entry.defaultRepo),
      entry.defaultRepo
    );
    const rev = String(opts.revision || "main").trim() || "main";
    return `https://huggingface.co/${repo}/resolve/${rev}/${hfPath}`;
  }
  if (opts.baseUrl) {
    return new URL(localPath, opts.baseUrl).href;
  }
  if (typeof globalThis.location !== "undefined" && globalThis.location?.href) {
    return new URL(`./${localPath}`, globalThis.location.href).href;
  }
  return `./${localPath}`;
}

export async function fetchCachedModelBytes(url, { cacheName = MODEL_CACHE_NAME, onProgress = null } = {}) {
  let cache = null;
  if (typeof globalThis.caches !== "undefined") {
    try {
      cache = await globalThis.caches.open(cacheName);
      const cachedResp = await cache.match(url);
      if (cachedResp && cachedResp.ok) {
        const buf = await cachedResp.arrayBuffer();
        const bytes = new Uint8Array(buf);
        onProgress?.({ url, loaded: bytes.byteLength, total: bytes.byteLength, cached: true });
        return bytes;
      }
    } catch (_) {
      cache = null;
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }

  const contentLen = Number(resp.headers.get("content-length") || 0);
  let bytes;
  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength) {
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.({ url, loaded, total: contentLen || loaded, cached: false });
      }
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.byteLength;
    }
  } else {
    const buf = await resp.arrayBuffer();
    bytes = new Uint8Array(buf);
    onProgress?.({ url, loaded: bytes.byteLength, total: bytes.byteLength, cached: false });
  }

  if (cache) {
    try {
      const storeResp = new Response(bytes, {
        status: 200,
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(bytes.byteLength),
        },
      });
      await cache.put(url, storeResp);
    } catch (_) {}
  }

  return bytes;
}

export async function clearModelCache(cacheName = MODEL_CACHE_NAME) {
  if (typeof globalThis.caches === "undefined") return false;
  return await globalThis.caches.delete(cacheName);
}
