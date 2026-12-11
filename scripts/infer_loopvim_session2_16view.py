#!/usr/bin/env python3
"""
Joint 16-View LoopViM Inference on ALL Session 2 Paired Frames
(L1 CPU float32, 3 threads, POSIX_FADV_DONTNEED).

Evaluates R=24 (and falls back to R=32 from the same encoded x_init if
10-COLMAP-subset rot_med_deg > 1.5 deg or raw_pinhole_cross_cm > 6.0 cm).

Outputs saved to /home/kaiser/projects/loopvim-litert/outputs/:
  - session2_loopvim_16view.npz
  - session2_loopvim_16view_report.json
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["TORCH_NUM_THREADS"] = "3"

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

torch.set_num_threads(3)

PROJECT_DIR = Path("/home/kaiser/projects/loopvim-litert")
SITE_DIR = Path("/home/kaiser/site_work/moge3_thermal_captures_20261208")
SOLV3R_SCRIPTS = Path("/home/kaiser/projects/solv3r-depthpro2-webgpu/scripts")
LOOPMAP_SCRIPTS = Path("/home/kaiser/projects/loopmap-litert/scripts")
LOOPVIM_SRC = PROJECT_DIR / "third_party/LoopViM/src"
CKPT_PATH = Path("/home/kaiser/checkpoints/loopvim/loopvim-stage4-conv-final/model.safetensors")

for _p in (str(LOOPVIM_SRC), str(SOLV3R_SCRIPTS), str(LOOPMAP_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _install_unused_dep_stubs() -> None:
    """Stub training/visualization-only deps so num_python runs pure inference cleanly."""
    if "open3d" not in sys.modules:
        sys.modules["open3d"] = types.ModuleType("open3d")
    if "accelerate" not in sys.modules:
        class _DummyAccelerator:
            pass
        acc_log = types.SimpleNamespace(get_logger=logging.getLogger)
        sys.modules["accelerate"] = types.SimpleNamespace(Accelerator=_DummyAccelerator, logging=acc_log)
        sys.modules["accelerate.logging"] = acc_log


_install_unused_dep_stubs()

from dvlt.model.loopvim.model import LoopViMModel  # noqa: E402
from dvlt.model.recurrent import _slice_expand_flatten  # noqa: E402
import benchmark_loopmap_vs_solv3r as bm  # noqa: E402
import benchmark_solv3r_merging_matrix as sm  # noqa: E402

ALL_16_TS = [
    "1796718566210", "1796718570263", "1796718575889", "1796718578161",
    "1796718583097", "1796718588589", "1796718594320", "1796718597916",
    "1796718607455", "1796718615518", "1796718622189", "1796718624801",
    "1796718627921", "1796718631186", "1796718632236", "1796718635118",
]
REG_10_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 15]
REG_10_TS = [ALL_16_TS[i] for i in REG_10_INDICES]
H_IN, W_IN = 378, 504


def load_upright_views(raw_dir: Path, timestamps: list[str]) -> tuple[torch.Tensor, np.ndarray]:
    """Load Session 2 upright landscape PNGs, resized cleanly to (1, S, 3, 378, 504)."""
    t_list, u8_list = [], []
    for ts in timestamps:
        with Image.open(raw_dir / f"moge_rgb_{ts}.png") as im:
            portrait = np.asarray(im.convert("RGB"), dtype=np.uint8)
        upright = np.ascontiguousarray(np.rot90(portrait, k=1))
        im_r = Image.fromarray(upright).resize((W_IN, H_IN), Image.Resampling.BILINEAR)
        u8 = np.asarray(im_r, dtype=np.uint8)
        u8_list.append(u8)
        t_list.append(np.transpose(u8.astype(np.float32) / 255.0, (2, 0, 1)))
    batch = torch.from_numpy(np.stack(t_list, axis=0)).unsqueeze(0).float()
    return batch, np.stack(u8_list, axis=0)


def load_loopvim_model(ckpt_path: Path, memory_capacity: int = 64, seed: int = 0) -> LoopViMModel:
    """Load loopvim-stage4-conv-final strictly in native float32 CPU and evict page cache."""
    sd = load_file(str(ckpt_path), device="cpu")
    fd = os.open(str(ckpt_path), os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)

    has_dec_ls = any("depth_decoder.blocks.0.ls1" in k for k in sd)
    model = LoopViMModel(
        img_size=504,
        patch_size=14,
        embed_dim=768,
        num_heads=12,
        num_register_tokens=4,
        patch_embed="dinov2_vitb14_reg",
        load_patch_embed_weights=False,
        decoder_depth=2,
        decoder_embed_dim=384,
        decoder_num_heads=6,
        camera_head=True,
        decoder_head_type="linear",
        depth_head_type="conv",
        decoder_init_values=0.01 if has_dec_ls else None,
        global_attention_mode="memory_dual_address",
        recurrent_depth=24,
        memory_capacity=memory_capacity,
        memory_init_seed=seed,
    )
    model.load_state_dict(sd, strict=True)
    del sd
    return model.float().eval()


def build_colmap_gt(sfm: dict[str, Any], timestamps: list[str]) -> dict[str, Any]:
    """Extract COLMAP GT camera extrinsics & span for an ordered timestamp list."""
    by_ts = {im["timestamp"]: im for im in sfm["images"]}
    views = [{"c2w_opencv": by_ts[ts]["c2w_opencv"]} for ts in timestamps]
    cams = np.asarray([np.asarray(v["c2w_opencv"], dtype=np.float64)[:3, 3] for v in views])
    span = max(float(np.linalg.norm(cams[i] - cams[j])) for i in range(len(cams)) for j in range(i + 1, len(cams)))
    return {"colmap_span_units": span, "views": views}


@torch.no_grad()
def evaluate_decode_16view(
    preds: dict[str, torch.Tensor],
    colmap_gt_10: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate 16-view LoopViM geometry, 10-view COLMAP subset accuracy, and panoramic yaw arc."""
    depth = preds["depth"][0, ..., 0].cpu().numpy().astype(np.float32)
    conf = preds["depth_conf"][0].cpu().numpy().astype(np.float32)
    pose_enc = preds["pose_enc"][0].cpu().numpy().astype(np.float32)
    wp_cv = preds["world_points"][0].cpu().numpy().astype(np.float32)
    wp_ray_gl = np.stack([wp_cv[..., 0], -wp_cv[..., 1], -wp_cv[..., 2]], axis=-1).astype(np.float32)

    S = depth.shape[0]
    pinhole_views, ray_views = [], []
    pinhole_pts_gl = np.empty_like(wp_ray_gl)
    for s in range(S):
        ext = sm.pose_enc_to_extri_intri(pose_enc[s], H_IN, W_IN)
        p_gl = sm.unproject_solv3r_gltf(depth[s], pose_enc[s], H_IN, W_IN)
        pinhole_pts_gl[s] = p_gl
        pinhole_views.append({"depth": depth[s], "conf": conf[s], "pose_enc": pose_enc[s], "ext": ext, "world_pts_gl": p_gl})
        ray_views.append({"depth": depth[s], "conf": conf[s], "pose_enc": pose_enc[s], "ext": ext, "world_pts_gl": wp_ray_gl[s]})

    pose_eval_10 = bm.evaluate_poses_vs_colmap([pinhole_views[i] for i in REG_10_INDICES], 1.0, colmap_gt_10)
    pinhole_stats = bm.measure_standalone_views(pinhole_views, 1.0)
    ray_stats = bm.measure_standalone_views(ray_views, 1.0)
    ray_diff_m = float(np.median(np.linalg.norm(pinhole_pts_gl[:, ::4, ::4] - wp_ray_gl[:, ::4, ::4], axis=-1)))

    # Compute per-view viewing yaw relative to view 0 (projected onto XZ plane around view 0 up)
    R0 = pinhole_views[0]["ext"]["R_gl"]
    fwd0 = R0 @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    right0 = R0 @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    up0 = R0 @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    fwd0_h = fwd0 - np.dot(fwd0, up0) * up0
    fwd0_h /= max(float(np.linalg.norm(fwd0_h)), 1e-12)
    right0_h = np.cross(fwd0_h, up0)
    right0_h /= max(float(np.linalg.norm(right0_h)), 1e-12)

    cam0_t = pinhole_views[0]["ext"]["t_gl"]
    per_view_pose = []
    for s in range(S):
        ext = pinhole_views[s]["ext"]
        f_s = ext["R_gl"] @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        f_h = f_s - np.dot(f_s, up0) * up0
        f_h /= max(float(np.linalg.norm(f_h)), 1e-12)
        yaw_deg = float(math.degrees(math.atan2(np.dot(f_h, right0_h), np.dot(f_h, fwd0_h))))
        rel_dist_units = float(np.linalg.norm(ext["t_gl"] - cam0_t))
        per_view_pose.append({
            "idx": s,
            "ts": ALL_16_TS[s],
            "in_colmap_10": s in REG_10_INDICES,
            "yaw_deg_rel0": round(yaw_deg, 2),
            "cam_dist_raw": round(rel_dist_units, 4),
            "fx_px": round(float(ext["fx"]), 2),
        })

    metrics = {
        "ate_pct_span_10colmap": pose_eval_10["ate_pct_span"],
        "rot_med_deg_10colmap": pose_eval_10["rot_med_deg"],
        "rot_max_deg_10colmap": pose_eval_10["rot_max_deg"],
        "raw_pinhole_cross_cm": pinhole_stats["cross_view_med_cm"],
        "raw_ray_cross_cm": ray_stats["cross_view_med_cm"],
        "pinhole_vs_ray_med_m": round(ray_diff_m, 4),
        "yaw_span_deg": round(max(v["yaw_deg_rel0"] for v in per_view_pose) - min(v["yaw_deg_rel0"] for v in per_view_pose), 2),
        "per_view_pose": per_view_pose,
    }
    arrays = {
        "depth": depth,
        "conf": conf,
        "pose_enc": pose_enc,
        "world_pts_gl": pinhole_pts_gl,
        "world_pts_ray_gl": wp_ray_gl,
    }
    return metrics, arrays


@torch.no_grad()
def main() -> int:
    t_all = time.perf_counter()
    out_dir = PROJECT_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = SITE_DIR / "data/raw"
    sfm = json.loads((SITE_DIR / "output/data/session2_colmap/colmap_session2_sfm.json").read_text(encoding="utf-8"))

    print("=== [1/3] Loading LoopViM (loopvim-stage4-conv-final, float32, 3 threads) ===", flush=True)
    t_load0 = time.perf_counter()
    model = load_loopvim_model(CKPT_PATH, memory_capacity=64, seed=0)
    t_load = time.perf_counter() - t_load0
    print(f"  Loaded 117.08M params in {t_load:.2f}s", flush=True)

    print("\n=== [2/3] Encoding all 16 Session 2 views ONCE & running R=24 (fallback R=32 if needed) ===", flush=True)
    imgs_16, rgbs_16 = load_upright_views(raw_dir, ALL_16_TS)
    colmap_gt_10 = build_colmap_gt(sfm, REG_10_TS)

    t_enc0 = time.perf_counter()
    z_0 = model._encode_images(imgs_16)
    B, S = imgs_16.shape[:2]
    reg_tok = model.register_token.expand(B, S, -1, -1).reshape(B * S, model.num_register_tokens, -1)
    cam_tok = _slice_expand_flatten(model.camera_token, B, S)
    x_init = torch.cat([cam_tok, reg_tok, z_0], dim=1)
    rope_pos = model._get_rope_positions(B * S, H_IN, W_IN, imgs_16.device)
    t_enc = time.perf_counter() - t_enc0
    print(f"  16-view encoder pass: {t_enc:.2f}s (tokens={tuple(x_init.shape)})", flush=True)

    def run_r(r_steps: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        t_s0 = time.perf_counter()
        feats, _ = model._solve(x_init.clone(), rope_pos, B=1, S=S, K=r_steps)
        t_solve = time.perf_counter() - t_s0
        t_d0 = time.perf_counter()
        preds = model._decode(feats, H_IN, W_IN, B=1, S=S, rope_pos=rope_pos)
        t_dec = time.perf_counter() - t_d0
        metrics, arrays = evaluate_decode_16view(preds, colmap_gt_10)
        row = {
            "R": r_steps,
            "C": 64,
            "seed": 0,
            "encode_16view_s": round(t_enc, 2),
            "solve_s": round(t_solve, 2),
            "decode_s": round(t_dec, 2),
            "total_with_enc_s": round(t_enc + t_solve + t_dec, 2),
            **metrics,
        }
        print(
            f"  [R={r_steps:2d}, C=64] solve={t_solve:5.2f}s, dec={t_dec:5.2f}s (tot={row['total_with_enc_s']:5.2f}s) | "
            f"colmap10_rot_med={row['rot_med_deg_10colmap']:5.2f} deg (max={row['rot_max_deg_10colmap']:5.2f}), ATE={row['ate_pct_span_10colmap']}% | "
            f"pin_cross={row['raw_pinhole_cross_cm']:5.2f} cm | yaw_span={row['yaw_span_deg']:6.2f} deg",
            flush=True,
        )
        return row, arrays

    runs = []
    row24, arr24 = run_r(24)
    runs.append((row24, arr24))
    if row24["rot_med_deg_10colmap"] > 1.5 or row24["raw_pinhole_cross_cm"] > 6.0:
        print("  -> Gate triggered (rot_med > 1.5 deg or pin_cross > 6.0 cm); evaluating R=32...", flush=True)
        row32, arr32 = run_r(32)
        runs.append((row32, arr32))

    best_row, best_arr = min(runs, key=lambda x: (x[0]["rot_med_deg_10colmap"], x[0]["raw_pinhole_cross_cm"]))
    best_r = int(best_row["R"])
    print(f"  => Selected R={best_r} for 16-view LoopViM output", flush=True)
    for vp in best_row["per_view_pose"]:
        tag = "COLMAP10" if vp["in_colmap_10"] else "NEW_PANO"
        print(f"    view {vp['idx']:2d} ({vp['ts']}, {tag}): yaw={vp['yaw_deg_rel0']:+7.2f} deg, cam_dist={vp['cam_dist_raw']:.4f}, fx={vp['fx_px']:.2f}", flush=True)

    np.savez_compressed(
        out_dir / "session2_loopvim_16view.npz",
        timestamps=np.array(ALL_16_TS),
        rgb_u8=rgbs_16,
        best_r=np.int32(best_r),
        **best_arr,
    )

    summary = {
        "model": "Inception3D/LoopViM (loopvim-stage4-conv-final)",
        "device": "L1 CPU float32 (3 threads)",
        "resolution_hw": [H_IN, W_IN],
        "num_views": 16,
        "timestamps": ALL_16_TS,
        "load_s": round(t_load, 2),
        "best_16view_R": best_r,
        "runs": [r for r, _ in runs],
        "selected": best_row,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    (out_dir / "session2_loopvim_16view_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== [3/3] Saved 16-view LoopViM outputs -> {out_dir} in {summary['total_wall_s']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
