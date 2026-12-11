---
license: other
license_name: apache-2.0-and-vggt-research
license_link: https://huggingface.co/1kaiser/loopvim-moge3-thermal-webgpu/blob/main/LICENSE_NOTICES.md
tags:
  - webgpu
  - litert
  - tflite
  - loopvim
  - moge-3
  - moge-2
  - 3d-reconstruction
  - thermal-3d
  - ht203u
  - browser-ml
library_name: litertjs
---

# LoopViM (`378×504`, `S=4` & `S=16`) — Browser WebGPU LiteRT Weights (`moge2_loopvim`)

WebGPU-compatible `.tflite` subgraphs of **LoopViM** (`Inception3D/LoopViM`, `loopvim-stage4-conv-final`, [`arXiv:2612.11715`](https://arxiv.org/abs/2612.11715)) exported for pure client-side multi-view 3D & **HT-203U** radiometric thermal reconstruction via `@litertjs/core@2.6.0`.

- **Live WebGPU App (`moge2_loopvim`):** [https://1kaiser.github.io/moge2_loopvim/](https://1kaiser.github.io/moge2_loopvim/) ([Portfolio](https://1kaiser.github.io/))
- **GitHub Source:** [https://github.com/1kaiser/moge2_loopvim](https://github.com/1kaiser/moge2_loopvim)
- **Companion MoGe-3 (5-Shard) & MoGe-2 ViT-S Weights:** [https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu](https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu)
- **Agent Skill (`agentskills.io`):** [`skills/loopvim-moge3-webgpu/SKILL.md`](./skills/loopvim-moge3-webgpu/SKILL.md)

## Hosted Model Assets (`173.33 MB` across 5 `.tflite` shards + host tokens)

| Component | HF Path | Quantization / Dtype | Size | SHA-256 Prefix |
| :--- | :--- | :--- | ---: | :--- |
| Host Tokens (`camera_token`, `register_token`) | `litert/loopvim_378x504/loopvim_host_params.json` | JSON | `0.10 MB` | `74fdee247561...` |
| DINOv2-B/14 Encoder (`[1,378,504,3] -> [1,972,768]`) | `litert/loopvim_378x504/loopvim_encoder_378x504_int8.tflite` | Weight-Only INT8 | `89.88 MB` | `9b0fa76ee47d...` |
| Persistent-Memory Loop Step (`S=4`, `tokens [4,977,768]`, `mem [1,276,768]`) | `litert/loopvim_378x504/loopvim_step_4x378x504_int8.tflite` | Weight-Only INT8 | `17.52 MB` | `857459a8a512...` |
| Persistent-Memory Loop Step (`S=16`, `tokens [16,977,768]`, `mem [1,1104,768]`) | `litert/loopvim_378x504/loopvim_step_16x378x504_int8.tflite` | Weight-Only INT8 | `32.46 MB` | `16b599491f61...` |
| Ray & Pose Head (`[1,977,768] -> rays[1,378,504,6], pose_enc[1,9]`) | `litert/loopvim_378x504/loopvim_ray_head_378x504_fp16.tflite` | FP16 weights / FP32 io | `9.48 MB` | `a86d33f9f32b...` |
| ConvStack Depth Head (`[1,977,768] -> depth, depth_conf [1,378,504]`) | `litert/loopvim_378x504/loopvim_depth_head_378x504_fp16.tflite` | FP16 weights / FP32 io | `23.99 MB` | `ac9ef204b091...` |

## Numerical Parity & WebGPU Verification

### 1. Native CPU End-to-End Gate (`ai_edge_litert` vs PyTorch FP32, `outputs/loopvim_export_report.json`)
- **4-View `S=4, R=16` (`step_4_int8`):** `rays_cos = 0.999982`, `pose_enc_cos = 0.999982`, `depth_cos = 0.999323`, `depth_med_rel_err = 0.0233`, `world_pts_cos = 0.999276`, `all_finite = true`
- **16-View `S=16, R=24` (`step_16_int8`):** `rays_cos = 0.999988`, `pose_enc_cos = 0.999996`, `depth_cos = 0.999010`, `depth_med_rel_err = 0.0259`, `world_pts_cos = 0.999005`, `all_finite = true`

### 2. Real Hardware Vulkan WebGPU Verification (Colab **NVIDIA Tesla T4**, Chrome `@litertjs/core@2.6.0`, `outputs/loopvim_litertjs_webgpu_report.json`)
All **5/5** LoopViM shards passed with **`0` partial GPU->CPU fallback ops** and **`0` invoke errors**:
- `loopvim_encoder_378x504_int8.tflite`: `cos_sim = 0.999882`, `96.1 ms`
- `loopvim_step_4x378x504_int8.tflite`: `tokens_out cos_sim = 0.999991`, `memory_out cos_sim = 0.999990`, `160.9 ms/step`
- `loopvim_step_16x378x504_int8.tflite`: `tokens_out cos_sim = 0.999991`, `memory_out cos_sim = 0.999990`, `476.4 ms/step`
- `loopvim_ray_head_378x504_fp16.tflite`: `rays cos_sim = 1.0`, `pose_enc cos_sim = 1.0`, `39.4 ms`
- `loopvim_depth_head_378x504_fp16.tflite`: `depth cos_sim = 1.0`, `depth_conf cos_sim = 1.0`, `58.2 ms`
- **Full Browser E2E (`session2_4view` + `MoGe-2 ViT-S` + `HT-203U` Thermal on Tesla T4):** `Stage A->C = 27.76 -> 10.07 cm`, `90.38%` thermal coverage, `0.76°C` median `|ΔT|`, `102,410` RGB / `92,163` Thermal-Only `0%`-grey triangles in `36.8 s`.

## Licensing
Source code modifications follow **Apache-2.0**. Derived LoopViM weights retain upstream **VGGT / NVIDIA Research** non-commercial research/evaluation restrictions; paired MoGe-3 & MoGe-2 weights are **MIT-licensed**. See [`LICENSE_NOTICES.md`](./LICENSE_NOTICES.md).
