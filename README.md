# LoopViM + MoGe-3 / MoGe-2 + HT-203U Thermal 3D — Browser WebGPU

Client-side multi-view metric 3D reconstruction and **HT-203U** radiometric thermal fusion running directly in WebGPU browsers via `@litertjs/core@2.6.0`:

- **Live Hosted App:** [https://1kaiser.github.io/moge2_loopvim/](https://1kaiser.github.io/moge2_loopvim/) ([Portfolio Index](https://1kaiser.github.io/))
- **Hugging Face LoopViM Weights (`173.33 MB`):** [https://huggingface.co/1kaiser/loopvim-moge3-thermal-webgpu](https://huggingface.co/1kaiser/loopvim-moge3-thermal-webgpu)
- **Hugging Face MoGe-3 & MoGe-2 Weights:** [https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu](https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu)
- **Agent Skill (`agentskills.io`):** [`web/skills/loopvim-moge3-webgpu/SKILL.md`](./web/skills/loopvim-moge3-webgpu/SKILL.md) | **Directory:** [`web/llms.txt`](./web/llms.txt)

## Architecture & Verification

1. **LoopViM Persistent-Memory Multi-View Transformer (`378×504`):** Shared DINOv2-B/14 INT8 encoder (`89.88 MB`), dual persistent-memory step shards (`S=4` fast `17.52 MB` & `S=16` `221°` panoramic `32.46 MB`), `DEPTH_TO_SPACE` FP16 ray/pose head (`9.48 MB`), and ConvStack FP16 depth head (`23.99 MB`). All **5/5** shards verified on real NVIDIA Tesla T4 Vulkan WebGPU (`partial_delegation = false`, `invoke_error_logged = false`, `cos_sim >= 0.999882`).
2. **Selectable Metric Depth Backbones (`480×640`):** **5-shard MoGe-3** (`432.18 MB`, compiled one shard at a time inside the ES-module Web Worker) or **MoGe-2 ViT-S INT8** (`40.70 MB`).
3. **HT-203U Thermal Calibration, 0%-Grey Split Wipe & Unlit Exports:** Brown-Conrady `Depth_F2_13DoF` distortion + optional browser `Depth_F3_PerFrame_Rot` (`±3°` Sobel-NCC), adaptive `Sim(3)` + `18×24` smooth grid warp, synchronized Three.js `gl.scissor` **RGB Left | Thermal-Only (0% Grey) Right** split slider, IEC 61966-2-1 linear `VEC4 UNSIGNED_SHORT` (`KHR_materials_unlit`) binary `.glb`, and Radiometric `.ply` (`temperature_c`) exports.

## Local Development & Verification

```bash
node web/server.js --port 8910
# Open http://127.0.0.1:8910/ in WebGPU-enabled Chrome
# Clean shutdown:
curl -X POST http://127.0.0.1:8910/api/shutdown

# Pure Node.js unit, skill, GLB, and Range/COOP/COEP suite:
OMP_NUM_THREADS=3 node scripts/test_loopvim_webapp.mjs --unit-only
```

## Licensing & Upstream Attribution

See [`LICENSE_NOTICES.md`](./LICENSE_NOTICES.md) for Apache-2.0 source notices, MIT MoGe-3 / MoGe-2 notices, and upstream VGGT / NVIDIA non-commercial research restrictions on derived LoopViM weights.
