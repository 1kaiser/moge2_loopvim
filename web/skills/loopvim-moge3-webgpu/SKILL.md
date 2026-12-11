---
name: loopvim-moge3-webgpu
description: >-
  Run client-side WebGPU multi-view 3D reconstruction and HT-203U radiometric thermal fusion
  using LoopViM (S=4 fast and S=16 panoramic persistent memory), 5-shard MoGe-3 distilled
  metric depth or MoGe-2 ViT-S, and synchronized RGB-left | 0%-grey Thermal-Only split rendering.
compatibility: >-
  Modern Chromium/Chrome 121+ with WebGPU enabled, served over HTTPS (GitHub Pages) or local
  COOP/COEP HTTP Range server (web/server.js) using @litertjs/core@2.6.0.
metadata:
  standard: agentskills.io
  version: "1.0.0"
  live_url: "https://1kaiser.github.io/moge2_loopvim/"
  repo_url: "https://github.com/1kaiser/moge2_loopvim"
---

# LoopViM + MoGe-3/2 + HT-203U Thermal WebGPU Single-Page App

## Endpoints & Model Hubs

- **Live Hosted App:** https://1kaiser.github.io/moge2_loopvim/
- **Portfolio Index:** https://1kaiser.github.io/
- **GitHub Repository:** https://github.com/1kaiser/moge2_loopvim
- **Canonical Agent Skill (`agentskills.io`):** https://1kaiser.github.io/moge2_loopvim/SKILL.md
- **LLM Endpoint Directory:** https://1kaiser.github.io/moge2_loopvim/llms.txt
- **In-Page Embedded Skill Tag:** `<script id="loopvim-agent-skill" type="text/markdown">` or `await window.LOOPVIM_AGENT_API.getSkillMarkdown()`
- **Hugging Face LoopViM Hub:** https://huggingface.co/1kaiser/loopvim-moge3-thermal-webgpu (`litert/loopvim_378x504/*`, `173.33 MB` across 5 shards + host params)
- **Hugging Face MoGe-3/2 Hub:** https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu (`litert/moge3_480x640/*`, `litert/moge2_480x640/*`)

## Architecture

1. **LoopViM Persistent-Memory Multi-View Transformer (`378×504`):**
   - Shared DINOv2-B/14 encoder (`loopvim_encoder_378x504_int8.tflite`, `89.88 MB`).
   - Dual persistent-memory step shards for `S=4` fast mode (`17.52 MB`) and `S=16` `221°` panoramic mode (`32.46 MB`) with step-0 `use_init` memory selection and zero control-flow ops.
   - Shared `ray_head` (`9.48 MB`, `DEPTH_TO_SPACE` `rays` + `pose_enc[9]`) and ConvStack `depth_head` (`23.99 MB`, `depth`, `depth_conf`).
2. **Depth Backbone Options (`480×640`):**
   - **MoGe-3 5-Shard (`432.18 MB` total, max shard `108.51 MB`):** `s0..s3` Stage 1 INT8 + `stage2_distilled` FP16 compiled sequentially one shard at a time inside an isolated ES-module Web Worker (`@litertjs/core@2.6.0`).
   - **MoGe-2 ViT-S (`40.70 MB`):** Single-shard fast metric depth option.
3. **HT-203U Raw Radiometric Thermal Calibration & 0%-Grey Split Rendering:**
   - Reads `256×192` little-endian `<u2` `.raw` frames (`(raw - 4405.0) * 0.0373349 + 3.9` °C) paired with portrait or landscape RGB frames (`4:3` center-crop + optional CCW portrait orientation fix).
   - Applies COLMAP RGB ray focal harmonization, Brown-Conrady `Depth_F2_13DoF` distortion (`r^2 <= 0.65` guard), optional browser `Depth_F3_PerFrame_Rot` (`±3°` Sobel-NCC), adaptive close-range/panoramic `Sim(3)` + `18×24` smooth grid warp, and dual-tier Z-buffered thermal projection.
   - Renders synchronized Three.js `gl.scissor` **RGB Left | Thermal-Only (0% Grey) Right** split-wipe view on a white (`#FFFFFF`) or dark background, with unlit IEC 61966-2-1 linear `VEC4 UNSIGNED_SHORT` (`KHR_materials_unlit`) binary `.glb` and Radiometric `.ply` (`temperature_c`) exports.

## URL Query Parameters

```text
https://1kaiser.github.io/moge2_loopvim/?modelSource=hf&preset=session2_4view&views=4&steps=16&depth=moge3&autorun=0
```

- `modelSource=hf|local` (defaults to `hf` on hosted HTTPS origins and `local` on `localhost`/`127.0.0.1`)
- `hfRepo=owner/repo` (overrides LoopViM HF repo, default `1kaiser/loopvim-moge3-thermal-webgpu`)
- `preset=session2_4view|session2_16view|today_20261210_4view|today_20261210_16view`
- `views=4|16`, `steps=8|16|24`, `depth=moge3|moge2`, `autorun=0|1`

## Local Launch

```bash
node web/server.js --port 8910
# Open http://127.0.0.1:8910/
# Clean shutdown when done:
curl -X POST http://127.0.0.1:8910/api/shutdown
```

## Programmatic Agent API (`window.LOOPVIM_AGENT_API` v1.0.0)

- `window.LOOPVIM_AGENT_API.version` -> `"1.0.0"`
- `await window.LOOPVIM_AGENT_API.getSkillMarkdown()` -> returns full `SKILL.md` text
- `window.LOOPVIM_AGENT_API.getState()` -> current UI & reconstruction state (`modelSource`, `hfRepo`, `viewMode`, `steps`, `depthModel`, `frameCount`, `splitRatio`, `bgMode`, `hasArtifact`)
- `window.LOOPVIM_AGENT_API.setModelSource("hf" | "local", hfRepo?)`
- `await window.LOOPVIM_AGENT_API.loadPreset("session2_4view" | "session2_16view" | "today_20261210_4view" | "today_20261210_16view")`
- `await window.LOOPVIM_AGENT_API.runPipeline({ viewMode: 4 | 16, steps: 8 | 16 | 24, depthModel: "moge3" | "moge2", enableThermal: true, enableF3: true, enableThOnly: true, enablePanoCrop: true, meshStride: 2 })`
- `window.LOOPVIM_AGENT_API.setSplitRatio(0.0 .. 1.0)`
- `window.LOOPVIM_AGENT_API.setBackground("white" | "dark")`
- `window.LOOPVIM_AGENT_API.exportGlb("rgb" | "thermal_only")` -> returns `Uint8Array` binary `.glb` (`KHR_materials_unlit`)
- `window.LOOPVIM_AGENT_API.exportPly()` -> returns `Uint8Array` radiometric `.ply`
- `window.LOOPVIM_AGENT_API.getLastReport()` -> returns telemetry & QA JSON report
