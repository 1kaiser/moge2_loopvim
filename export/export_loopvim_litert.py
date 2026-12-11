#!/usr/bin/env python3
"""
Sharded PyTorch -> NHWC TensorFlow -> LiteRT Exporter for LoopViM
at fixed static spatial size H=378, W=504 (patch_size=14, 27x36=972 patches, 977 tokens/view)
with both S=4 (fast) and S=16 (panoramic) persistent-memory step shards.

Produces 5 zero-custom-op <=250 MB .tflite subgraphs + loopvim_host_params.{json,npz}:
  1. loopvim_encoder_378x504_int8.tflite        : image [1, 378, 504, 3] -> patch_tokens [1, 972, 768]
  2. loopvim_step_4x378x504_<prec>.tflite       : tokens [4, 977, 768], memory [1, 276, 768], t_pair [1, 2], use_init [1]
  3. loopvim_step_16x378x504_<prec>.tflite      : tokens [16, 977, 768], memory [1, 1104, 768], t_pair [1, 2], use_init [1]
  4. loopvim_ray_head_378x504_fp16.tflite       : tokens [1, 977, 768] -> rays [1, 378, 504, 6], pose_enc [1, 9]
  5. loopvim_depth_head_378x504_fp16.tflite     : tokens [1, 977, 768] -> depth [1, 378, 504], depth_conf [1, 378, 504]
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from PIL import Image, ImageOps

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(PROJECT_DIR / "models"))).resolve()
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_DIR / "outputs"))).resolve()
SAMPLE_DIR = Path(os.environ.get("SAMPLE_DIR", str(PROJECT_DIR / "sample_frames"))).resolve()
DEFAULT_CKPT = "/home/kaiser/checkpoints/loopvim/loopvim-stage4-conv-final/model.safetensors"

EXPORT_H, EXPORT_W = 378, 504
PATCH_SIZE = 14
PATCH_H, PATCH_W = EXPORT_H // PATCH_SIZE, EXPORT_W // PATCH_SIZE  # 27, 36
N_PATCHES = PATCH_H * PATCH_W  # 972
PREFIX_TOKENS = 5  # 1 camera + 4 register tokens
SEQ_TOKENS = PREFIX_TOKENS + N_PATCHES  # 977
EMBED_DIM = 768
NUM_HEADS = 12
HEAD_DIM = 64
DEC_DIM = 384
DEC_HEADS = 6
DEC_HEAD_DIM = 64
MEM_CAP = 64
MEM_SEED = 0
MAX_SHARD_MB = 250.0
DEFAULT_STEPS_MAP = {4: 16, 16: 24}
ALL_SHARDS = ("encoder", "step_4", "step_16", "ray_head", "depth_head")

SESSION2_16_TS = [
    "1796718566210", "1796718570263", "1796718575889", "1796718578161",
    "1796718583097", "1796718588589", "1796718594320", "1796718597916",
    "1796718607455", "1796718615518", "1796718622189", "1796718624801",
    "1796718627921", "1796718631186", "1796718632236", "1796718635118",
]
SESSION2_4_INDICES = [0, 2, 4, 5]


def _install_unused_dep_stubs() -> None:
    if "open3d" not in sys.modules:
        sys.modules["open3d"] = types.ModuleType("open3d")
    if "accelerate" not in sys.modules:
        class _DummyAccelerator:
            pass
        acc_log = types.SimpleNamespace(get_logger=logging.getLogger)
        sys.modules["accelerate"] = types.SimpleNamespace(Accelerator=_DummyAccelerator, logging=acc_log)
        sys.modules["accelerate.logging"] = acc_log


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_upright_sample_frames(sample_dir: Path) -> tuple[np.ndarray, list[str]]:
    """Load 16 ordered upright RGB PNGs resized to (16, 3, 378, 504) NCHW float32."""
    ts_files: list[tuple[str, Path]] = []
    for ts in SESSION2_16_TS:
        cand = sample_dir / f"moge_rgb_{ts}.png"
        if cand.exists():
            ts_files.append((ts, cand))
    if len(ts_files) < 16:
        all_imgs = sorted(list(sample_dir.glob("*.png")) + list(sample_dir.glob("*.jpg")))
        assert len(all_imgs) >= 16, f"Expected >=16 frames in {sample_dir}, found {len(all_imgs)}"
        ts_files = [(p.stem, p) for p in all_imgs[:16]]

    arrs = []
    names = []
    for label, p in ts_files:
        with Image.open(p) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
            raw = np.asarray(im, dtype=np.uint8)
        # Phone captures are 480x640 portrait; rotate CCW 90 deg to match calibrated upright landscape.
        if raw.shape[0] > raw.shape[1]:
            raw = np.ascontiguousarray(np.rot90(raw, k=1))
        im_res = Image.fromarray(raw).resize((EXPORT_W, EXPORT_H), Image.Resampling.BILINEAR)
        u8 = np.asarray(im_res, dtype=np.uint8)
        arrs.append(np.transpose(u8.astype(np.float32) / 255.0, (2, 0, 1)))
        names.append(label)
    return np.stack(arrs, axis=0).astype(np.float32), names


def _pack_attn_block(blk, prefix: str, dst: dict[str, np.ndarray], dim: int) -> dict[str, Any]:
    dst[prefix + "ln1_w"] = blk.norm1.weight.detach().cpu().float().numpy().copy()
    dst[prefix + "ln1_b"] = blk.norm1.bias.detach().cpu().float().numpy().copy()

    attn = blk.attn
    qkv_w_t = attn.qkv.weight.detach().cpu().float().numpy().T.copy()  # [dim, 3*dim]
    dst[prefix + "qkv_w"] = qkv_w_t
    dst[prefix + "mq_w"] = qkv_w_t[:, :dim].copy()
    dst[prefix + "mk_w"] = qkv_w_t[:, dim : 2 * dim].copy()
    if attn.qkv.bias is not None:
        qkv_b = attn.qkv.bias.detach().cpu().float().numpy()
        dst[prefix + "q_b"] = qkv_b[0:dim].copy()
        dst[prefix + "k_b"] = qkv_b[dim : 2 * dim].copy()
        dst[prefix + "v_b"] = qkv_b[2 * dim : 3 * dim].copy()
        has_qkv_bias = True
    else:
        has_qkv_bias = False

    has_qk_norm = hasattr(attn.q_norm, "weight") and attn.q_norm.weight is not None
    if has_qk_norm:
        dst[prefix + "qn_w"] = attn.q_norm.weight.detach().cpu().float().numpy().copy()
        dst[prefix + "qn_b"] = attn.q_norm.bias.detach().cpu().float().numpy().copy()
        dst[prefix + "kn_w"] = attn.k_norm.weight.detach().cpu().float().numpy().copy()
        dst[prefix + "kn_b"] = attn.k_norm.bias.detach().cpu().float().numpy().copy()
        qk_norm_eps = float(attn.q_norm.eps)
    else:
        qk_norm_eps = 1e-5

    dst[prefix + "proj_w"] = attn.proj.weight.detach().cpu().float().numpy().T.copy()
    has_proj_bias = attn.proj.bias is not None
    if has_proj_bias:
        dst[prefix + "proj_b"] = attn.proj.bias.detach().cpu().float().numpy().copy()

    has_ls1 = hasattr(blk.ls1, "gamma")
    if has_ls1:
        dst[prefix + "ls1"] = blk.ls1.gamma.detach().cpu().float().numpy().copy()

    dst[prefix + "ln2_w"] = blk.norm2.weight.detach().cpu().float().numpy().copy()
    dst[prefix + "ln2_b"] = blk.norm2.bias.detach().cpu().float().numpy().copy()

    mlp = blk.mlp
    is_swiglu = hasattr(mlp, "w12")
    if is_swiglu:
        dst[prefix + "w12_w"] = mlp.w12.weight.detach().cpu().float().numpy().T.copy()
        dst[prefix + "w12_b"] = mlp.w12.bias.detach().cpu().float().numpy().copy()
        dst[prefix + "w3_w"] = mlp.w3.weight.detach().cpu().float().numpy().T.copy()
        dst[prefix + "w3_b"] = mlp.w3.bias.detach().cpu().float().numpy().copy()
        has_ffn_bias = True
    else:
        dst[prefix + "fc1_w"] = mlp.fc1.weight.detach().cpu().float().numpy().T.copy()
        has_ffn_bias = mlp.fc1.bias is not None
        if has_ffn_bias:
            dst[prefix + "fc1_b"] = mlp.fc1.bias.detach().cpu().float().numpy().copy()
            dst[prefix + "fc2_b"] = mlp.fc2.bias.detach().cpu().float().numpy().copy()
        dst[prefix + "fc2_w"] = mlp.fc2.weight.detach().cpu().float().numpy().T.copy()

    has_ls2 = hasattr(blk.ls2, "gamma")
    if has_ls2:
        dst[prefix + "ls2"] = blk.ls2.gamma.detach().cpu().float().numpy().copy()

    has_depth_scale = getattr(blk, "depth_scale", None) is not None
    if has_depth_scale:
        ds = blk.depth_scale
        dst[prefix + "ds_freqs"] = ds.freqs.detach().cpu().float().numpy().reshape(1, -1).copy()
        dst[prefix + "ds_w0"] = ds.proj[0].weight.detach().cpu().float().numpy().T.copy()
        dst[prefix + "ds_b0"] = ds.proj[0].bias.detach().cpu().float().numpy().copy()
        dst[prefix + "ds_w2"] = ds.proj[2].weight.detach().cpu().float().numpy().T.copy()
        dst[prefix + "ds_b2"] = ds.proj[2].bias.detach().cpu().float().numpy().copy()

    return {
        "ln1_eps": float(blk.norm1.eps),
        "ln2_eps": float(blk.norm2.eps),
        "qk_norm_eps": qk_norm_eps,
        "has_qkv_bias": has_qkv_bias,
        "has_qk_norm": has_qk_norm,
        "has_proj_bias": has_proj_bias,
        "has_ls1": has_ls1,
        "has_ls2": has_ls2,
        "is_swiglu": is_swiglu,
        "has_ffn_bias": has_ffn_bias,
        "has_depth_scale": has_depth_scale,
    }


def _pack_decoder_conv_stage(dh, prefix: str, dst: dict[str, np.ndarray]) -> dict[str, Any]:
    up_meta = []
    for si, stage in enumerate(dh.upsample_blocks):
        ct = stage[0][0]
        w_ct = ct.weight.detach().cpu().float().numpy()  # [Cin, Cout, 2, 2]
        dst[f"{prefix}u{si}_ct_w"] = np.transpose(w_ct, (0, 2, 3, 1)).reshape(1, 1, w_ct.shape[0], 4 * w_ct.shape[1]).copy()
        dst[f"{prefix}u{si}_ct_b"] = ct.bias.detach().cpu().float().numpy().copy()

        c1 = stage[0][1]
        dst[f"{prefix}u{si}_c1_w"] = np.transpose(c1.weight.detach().cpu().float().numpy(), (2, 3, 1, 0)).copy()
        dst[f"{prefix}u{si}_c1_b"] = c1.bias.detach().cpu().float().numpy().copy()

        res_meta = []
        for ri in range(1, len(stage)):
            rcu = stage[ri].layers
            gn1, cv1, gn2, cv2 = rcu[0], rcu[2], rcu[3], rcu[5]
            rp = f"{prefix}u{si}_r{ri}_"
            dst[rp + "gn1_w"] = gn1.weight.detach().cpu().float().numpy().copy()
            dst[rp + "gn1_b"] = gn1.bias.detach().cpu().float().numpy().copy()
            dst[rp + "cv1_w"] = np.transpose(cv1.weight.detach().cpu().float().numpy(), (2, 3, 1, 0)).copy()
            dst[rp + "cv1_b"] = cv1.bias.detach().cpu().float().numpy().copy()
            dst[rp + "gn2_w"] = gn2.weight.detach().cpu().float().numpy().copy()
            dst[rp + "gn2_b"] = gn2.bias.detach().cpu().float().numpy().copy()
            dst[rp + "cv2_w"] = np.transpose(cv2.weight.detach().cpu().float().numpy(), (2, 3, 1, 0)).copy()
            dst[rp + "cv2_b"] = cv2.bias.detach().cpu().float().numpy().copy()
            res_meta.append({
                "gn1_groups": int(gn1.num_groups),
                "gn1_eps": float(gn1.eps),
                "gn2_groups": int(gn2.num_groups),
                "gn2_eps": float(gn2.eps),
            })
        up_meta.append({"res": res_meta})

    ob0, ob2 = dh.output_block[0], dh.output_block[2]
    dst[prefix + "ob0_w"] = np.transpose(ob0.weight.detach().cpu().float().numpy(), (2, 3, 1, 0)).copy()
    dst[prefix + "ob0_b"] = ob0.bias.detach().cpu().float().numpy().copy()
    dst[prefix + "ob2_w"] = np.transpose(ob2.weight.detach().cpu().float().numpy(), (2, 3, 1, 0)).copy()
    dst[prefix + "ob2_b"] = ob2.bias.detach().cpu().float().numpy().copy()
    return {"upsamples": up_meta}


def _compute_memory_selector_matrix(num_views: int, mem_cap: int = MEM_CAP, seed: int = MEM_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Build exact deterministic binary selection matrix matching LoopedAABlock.initialize_working_memory."""
    import torch

    total_patch = num_views * N_PATCHES
    num_sel = num_views * mem_cap
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    scores = torch.rand(1, total_patch, generator=gen, dtype=torch.float32, device="cpu")
    sel_idx = scores.topk(num_sel, dim=1, largest=False).indices.sort(dim=1).values[0].numpy().astype(np.int32)
    sel_mat = np.zeros((total_patch, num_sel), dtype=np.float32)
    sel_mat[sel_idx, np.arange(num_sel)] = 1.0
    return sel_idx, sel_mat


def extract_pt_phase(ckpt: Path, sample_dir: Path, bridge_dir: Path, models_dir: Path, steps4: int, steps16: int) -> None:
    _install_unused_dep_stubs()
    from safetensors.torch import load_file
    import torch

    from dvlt.model.dvlt.blocks import LoopedAABlock
    from dvlt.model.loopvim.model import LoopViMModel
    from dvlt.model.recurrent import _slice_expand_flatten
    from dvlt.model_components.pose_encoding import create_uv_grid

    bridge_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    device = "cpu"
    t0 = time.time()
    print(f"[LoopViM-PT] Loading '{ckpt}' on CPU FP32...", flush=True)

    sd = load_file(str(ckpt), device="cpu")
    has_dec_ls = any("depth_decoder.blocks.0.ls1" in k for k in sd)
    model = LoopViMModel(
        img_size=504,
        patch_size=PATCH_SIZE,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_register_tokens=PREFIX_TOKENS - 1,
        patch_embed="dinov2_vitb14_reg",
        load_patch_embed_weights=False,
        decoder_depth=2,
        decoder_embed_dim=DEC_DIM,
        decoder_num_heads=DEC_HEADS,
        camera_head=True,
        decoder_head_type="linear",
        depth_head_type="conv",
        decoder_init_values=0.01 if has_dec_ls else None,
        global_attention_mode="memory_dual_address",
        recurrent_depth=steps16,
        memory_capacity=MEM_CAP,
        memory_init_seed=MEM_SEED,
    )
    model.load_state_dict(sd, strict=True)
    del sd
    model = model.to(device).float().eval()

    imgs_16_nchw_np, frame_labels = load_upright_sample_frames(sample_dir)
    imgs_4_nchw_np = imgs_16_nchw_np[SESSION2_4_INDICES]

    orig_autocast = torch.autocast
    torch.autocast = lambda *a, **kw: contextlib.nullcontext()
    try:
        with torch.inference_mode():
            # Shared 16-view encode
            imgs_16_t = torch.from_numpy(imgs_16_nchw_np).unsqueeze(0).to(device)
            z0_16_all = model._encode_images(imgs_16_t)  # [16, 972, 768]
            dino = model.patch_embed_encoder
            dummy_tok = torch.zeros(1, 1 + N_PATCHES, EMBED_DIM, device=device, dtype=torch.float32)
            enc_pos_embed = dino.interpolate_pos_encoding(dummy_tok, EXPORT_H, EXPORT_W).detach().cpu().numpy().astype(np.float32)

            def _trace_sequence(n_views: int, z0_patch: torch.Tensor, imgs_sub_np: np.ndarray, k_steps: int) -> dict[str, np.ndarray]:
                reg_tok = model.register_token.expand(1, n_views, -1, -1).reshape(n_views, PREFIX_TOKENS - 1, -1)
                cam_tok = _slice_expand_flatten(model.camera_token, 1, n_views)
                x_init = torch.cat([cam_tok, reg_tok, z0_patch], dim=1)  # [S, 977, 768]
                rope_pos = model._get_rope_positions(n_views, EXPORT_H, EXPORT_W, device)  # [S, 977, 2]
                blk = model.recurrent_blocks[0]

                ts = torch.linspace(0.0, 1.0, k_steps).tolist()
                x_cur = x_init.clone()
                mem_cur = None
                x_s1 = mem_s1 = x_s2 = mem_s2 = None
                for step_i in range(k_steps):
                    t_now = ts[step_i]
                    t_next = ts[step_i + 1] if step_i + 1 < k_steps else 1.0
                    tp = torch.tensor([[t_now, t_next]], device=device, dtype=torch.float32)
                    x_cur, mem_cur = blk(
                        x_cur,
                        tp.expand(n_views, -1),
                        tp,
                        rope_pos,
                        1,
                        n_views,
                        memory_tokens=mem_cur,
                        global_attention_mode="memory_dual_address",
                        num_register_tokens=PREFIX_TOKENS - 1,
                        memory_init_seed=MEM_SEED,
                        memory_capacity=MEM_CAP,
                    )
                    if step_i == 0:
                        x_s1 = x_cur.clone()
                        mem_s1 = mem_cur.clone()
                    elif step_i == 1:
                        x_s2 = x_cur.clone()
                        mem_s2 = mem_cur.clone()
                x_final = x_cur
                preds = model._decode(x_final, EXPORT_H, EXPORT_W, 1, n_views, rope_pos)

                # Verify selector matrix equivalence cleanly on frame_attn output
                t0_pair = torch.tensor([[ts[0], ts[1]]], device=device, dtype=torch.float32).expand(n_views, -1)
                x_fa0 = blk.frame_attn(x_init, t0_pair, pos=rope_pos)
                ref_init_mem = LoopedAABlock.initialize_working_memory(x_fa0, 1, n_views, PREFIX_TOKENS - 1, MEM_CAP, MEM_SEED).cpu().numpy()
                _, sel_mat = _compute_memory_selector_matrix(n_views, MEM_CAP, MEM_SEED)
                x_fa0_np = x_fa0.cpu().numpy()
                sampled_mat = (x_fa0_np[:, PREFIX_TOKENS:, :].reshape(n_views * N_PATCHES, EMBED_DIM).T @ sel_mat).T.reshape(n_views, MEM_CAP, EMBED_DIM)
                test_init_mem = np.concatenate([x_fa0_np[:, :PREFIX_TOKENS, :], sampled_mat], axis=1).reshape(1, n_views * (PREFIX_TOKENS + MEM_CAP), EMBED_DIM)
                assert np.max(np.abs(test_init_mem - ref_init_mem)) < 1e-6, "Selector matrix mismatch!"

                return {
                    "imgs_nhwc": np.transpose(imgs_sub_np, (0, 2, 3, 1)).astype(np.float32),
                    "z0_patch": z0_patch.cpu().numpy().astype(np.float32),
                    "x_init": x_init.cpu().numpy().astype(np.float32),
                    "x_step1": x_s1.cpu().numpy().astype(np.float32),
                    "mem_step1": mem_s1.cpu().numpy().astype(np.float32),
                    "x_step2": x_s2.cpu().numpy().astype(np.float32),
                    "mem_step2": mem_s2.cpu().numpy().astype(np.float32),
                    "x_final": x_final.cpu().numpy().astype(np.float32),
                    "mem_final": mem_cur.cpu().numpy().astype(np.float32),
                    "rays": preds["rays"][0].cpu().numpy().astype(np.float32),
                    "depth": preds["depth"][0, ..., 0].cpu().numpy().astype(np.float32),
                    "depth_conf": preds["depth_conf"][0].cpu().numpy().astype(np.float32),
                    "world_points": preds["world_points"][0].cpu().numpy().astype(np.float32),
                    "pose_enc": preds["pose_enc"][0].cpu().numpy().astype(np.float32),
                    "ts": np.asarray(ts, dtype=np.float32),
                }

            print(f"[LoopViM-PT] Tracing S=4 (R={steps4}) & S=16 (R={steps16})...", flush=True)
            refs_4 = _trace_sequence(4, z0_16_all[SESSION2_4_INDICES], imgs_4_nchw_np, steps4)
            refs_16 = _trace_sequence(16, z0_16_all, imgs_16_nchw_np, steps16)

            # RoPE tables for S=1 (broadcast cleanly to S=4 / S=16)
            pos1 = model._get_rope_positions(1, EXPORT_H, EXPORT_W, device)  # [1, 977, 2]
            max_pos = int(pos1.max()) + 1
            cos_aa, sin_aa = model.rope._compute_frequency_components(HEAD_DIM // 2, max_pos, device, torch.float32)
            v_cos = cos_aa[pos1[:, :, 0]][:, None, :, :].cpu().numpy().astype(np.float32)
            v_sin = sin_aa[pos1[:, :, 0]][:, None, :, :].cpu().numpy().astype(np.float32)
            h_cos = cos_aa[pos1[:, :, 1]][:, None, :, :].cpu().numpy().astype(np.float32)
            h_sin = sin_aa[pos1[:, :, 1]][:, None, :, :].cpu().numpy().astype(np.float32)

            cos_dec, sin_dec = model.rope._compute_frequency_components(DEC_HEAD_DIM // 2, max_pos, device, torch.float32)
            dv_cos = cos_dec[pos1[:, :, 0]][:, None, :, :].cpu().numpy().astype(np.float32)
            dv_sin = sin_dec[pos1[:, :, 0]][:, None, :, :].cpu().numpy().astype(np.float32)
            dh_cos = cos_dec[pos1[:, :, 1]][:, None, :, :].cpu().numpy().astype(np.float32)
            dh_sin = sin_dec[pos1[:, :, 1]][:, None, :, :].cpu().numpy().astype(np.float32)

            aspect_ratio = EXPORT_W / EXPORT_H
            uv_grids = {}
            for gh, gw in [(PATCH_H, PATCH_W), (PATCH_H * 2, PATCH_W * 2), (PATCH_H * 4, PATCH_W * 4), (EXPORT_H, EXPORT_W)]:
                uv = create_uv_grid(gw, gh, aspect_ratio=aspect_ratio, dtype=torch.float32, device=device)
                uv_grids[f"uv_{gh}x{gw}"] = uv.unsqueeze(0).cpu().numpy().astype(np.float32)
    finally:
        torch.autocast = orig_autocast

    print(f"[LoopViM-PT] Extracted references in {time.time() - t0:.1f}s", flush=True)
    np.savez(bridge_dir / "pt_refs_4.npz", **refs_4)
    np.savez(bridge_dir / "pt_refs_16.npz", **refs_16)

    cam_tok_np = model.camera_token.detach().cpu().float().numpy()  # (1, 2, 1, 768)
    reg_tok_np = model.register_token.detach().cpu().float().numpy()  # (1, 1, 4, 768)
    np.savez(models_dir / "loopvim_host_params.npz", camera_token=cam_tok_np, register_token=reg_tok_np)

    host_json = {
        "model": "Inception3D/LoopViM (loopvim-stage4-conv-final)",
        "H": EXPORT_H,
        "W": EXPORT_W,
        "patch_size": PATCH_SIZE,
        "n_patches": N_PATCHES,
        "prefix_tokens": PREFIX_TOKENS,
        "n_tokens": SEQ_TOKENS,
        "embed_dim": EMBED_DIM,
        "memory_capacity": MEM_CAP,
        "num_register_tokens": PREFIX_TOKENS - 1,
        "memory_tokens_per_view": PREFIX_TOKENS + MEM_CAP,
        "memory_init_seed": MEM_SEED,
        "default_steps_4": steps4,
        "default_steps_16": steps16,
        "frame_labels": frame_labels,
        "camera_token_ref": cam_tok_np[0, 0, 0].round(7).tolist(),
        "camera_token_other": cam_tok_np[0, 1, 0].round(7).tolist(),
        "register_token": reg_tok_np[0, 0].round(7).tolist(),
        "step_files": {
            "4": "loopvim_step_4x378x504_int8.tflite",
            "16": "loopvim_step_16x378x504_int8.tflite",
        },
    }
    (models_dir / "loopvim_host_params.json").write_text(json.dumps(host_json), encoding="utf-8")

    # Pack encoder
    meta: dict[str, Any] = {"height": EXPORT_H, "width": EXPORT_W, "patch_size": PATCH_SIZE, "steps4": steps4, "steps16": steps16}
    enc_w: dict[str, np.ndarray] = {
        "image_mean": model._resnet_mean.detach().cpu().float().numpy().reshape(1, 1, 1, 3),
        "image_inv_std": (1.0 / model._resnet_std.detach().cpu().float().numpy().reshape(1, 1, 1, 3)),
        "patch_proj_w": np.transpose(dino.patch_embed.proj.weight.detach().cpu().float().numpy(), (2, 3, 1, 0)).copy(),
        "patch_proj_b": dino.patch_embed.proj.bias.detach().cpu().float().numpy().copy(),
        "cls_token": dino.cls_token.detach().cpu().float().numpy().copy(),
        "reg_tokens": dino.register_tokens.detach().cpu().float().numpy().copy(),
        "pos_embed": enc_pos_embed,
        "norm_w": getattr(dino.norm, "weight", None).detach().cpu().float().numpy().copy() if getattr(dino.norm, "weight", None) is not None else np.ones(EMBED_DIM, np.float32),
        "norm_b": getattr(dino.norm, "bias", None).detach().cpu().float().numpy().copy() if getattr(dino.norm, "bias", None) is not None else np.zeros(EMBED_DIM, np.float32),
    }
    enc_blocks_meta = [_pack_attn_block(blk, f"eb{bi}_", enc_w, EMBED_DIM) for bi, blk in enumerate(dino.blocks)]
    np.savez(bridge_dir / "encoder.npz", **enc_w)
    meta["encoder"] = {"blocks": enc_blocks_meta, "norm_eps": float(dino.norm.eps), "norm_affine": getattr(dino.norm, "weight", None) is not None, "num_reg": int(dino.num_register_tokens)}

    # Pack step_4 and step_16
    blk = model.recurrent_blocks[0]
    step_base_w: dict[str, np.ndarray] = {"v_cos": v_cos, "v_sin": v_sin, "h_cos": h_cos, "h_sin": h_sin}
    frame_meta = _pack_attn_block(blk.frame_attn, "fa_", step_base_w, EMBED_DIM)
    global_meta = _pack_attn_block(blk.global_attn, "ga_", step_base_w, EMBED_DIM)
    meta["step"] = {"frame": frame_meta, "global": global_meta, "gate_mode": "gated", "time_mode": model.time_conditioning}
    for n_v in (4, 16):
        _, sel_mat = _compute_memory_selector_matrix(n_v, MEM_CAP, MEM_SEED)
        np.savez(bridge_dir / f"step_{n_v}.npz", sel_mat_right=sel_mat, **step_base_w)

    # Pack ray_head
    rd = model.ray_decoder
    ray_w: dict[str, np.ndarray] = {
        "v_cos": dv_cos, "v_sin": dv_sin, "h_cos": dh_cos, "h_sin": dh_sin,
        "proj_in_w": rd.proj_in.weight.detach().cpu().float().numpy().T.copy(),
        "proj_in_b": rd.proj_in.bias.detach().cpu().float().numpy().copy(),
        "norm_w": rd.norm.weight.detach().cpu().float().numpy().copy(),
        "norm_b": rd.norm.bias.detach().cpu().float().numpy().copy(),
        "head_w": rd.head.weight.detach().cpu().float().numpy().T.copy(),
        "head_b": rd.head.bias.detach().cpu().float().numpy().copy(),
    }
    rd_blocks_meta = [_pack_attn_block(b, f"rb{bi}_", ray_w, DEC_DIM) for bi, b in enumerate(rd.blocks)]
    ch = model.camera_head
    ray_w.update({
        "ch_ln_w": ch.mlp[0].weight.detach().cpu().float().numpy().copy(),
        "ch_ln_b": ch.mlp[0].bias.detach().cpu().float().numpy().copy(),
        "ch_fc1_w": ch.mlp[1].weight.detach().cpu().float().numpy().T.copy(),
        "ch_fc1_b": ch.mlp[1].bias.detach().cpu().float().numpy().copy(),
        "ch_fc2_w": ch.mlp[3].weight.detach().cpu().float().numpy().T.copy(),
        "ch_fc2_b": ch.mlp[3].bias.detach().cpu().float().numpy().copy(),
        "ch_out_w": ch.fc_pose.weight.detach().cpu().float().numpy().T.copy(),
        "ch_out_b": ch.fc_pose.bias.detach().cpu().float().numpy().copy(),
    })
    np.savez(bridge_dir / "ray_head.npz", **ray_w)
    meta["ray_head"] = {"blocks": rd_blocks_meta, "norm_eps": float(rd.norm.eps), "ch_ln_eps": float(ch.mlp[0].eps)}

    # Pack depth_head
    dd = model.depth_decoder
    dep_w: dict[str, np.ndarray] = {
        "v_cos": dv_cos, "v_sin": dv_sin, "h_cos": dh_cos, "h_sin": dh_sin,
        "proj_in_w": dd.proj_in.weight.detach().cpu().float().numpy().T.copy(),
        "proj_in_b": dd.proj_in.bias.detach().cpu().float().numpy().copy(),
        "norm_w": dd.norm.weight.detach().cpu().float().numpy().copy(),
        "norm_b": dd.norm.bias.detach().cpu().float().numpy().copy(),
        **uv_grids,
    }
    dd_blocks_meta = [_pack_attn_block(b, f"db{bi}_", dep_w, DEC_DIM) for bi, b in enumerate(dd.blocks)]
    conv_meta = _pack_decoder_conv_stage(dd, "dc_", dep_w)
    np.savez(bridge_dir / "depth_head.npz", **dep_w)
    meta["depth_head"] = {"blocks": dd_blocks_meta, "norm_eps": float(dd.norm.eps), **conv_meta}

    (bridge_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[LoopViM-PT] Saved all 5 shard payloads & refs to {bridge_dir}", flush=True)


def _setup_cpu_tf():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow as tf
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    import ai_edge_litert.interpreter as litert
    return tf, litert.Interpreter


def _tf_helpers(tf):
    def tf_layernorm(x, gamma, beta, eps: float):
        mean, var = tf.nn.moments(x, axes=[-1], keepdims=True)
        out = (x - mean) * tf.math.rsqrt(var + eps)
        if gamma is not None and beta is not None:
            out = out * gamma + beta
        return out

    def tf_groupnorm_nhwc(x, gamma, beta, num_groups: int, eps: float):
        # x: [1, H, W, C] — keep rank <= 4 via reshaped [H, W, G, C/G]
        b, h, w, c = x.shape[0], x.shape[1], x.shape[2], x.shape[3]
        cg = c // num_groups
        assert b == 1
        xr = tf.reshape(x, [h, w, num_groups, cg])
        m = tf.reduce_mean(xr, axis=3, keepdims=True)
        m = tf.reduce_mean(m, axis=1, keepdims=True)
        m = tf.reduce_mean(m, axis=0, keepdims=True)
        sq = tf.math.squared_difference(xr, m)
        v = tf.reduce_mean(sq, axis=3, keepdims=True)
        v = tf.reduce_mean(v, axis=1, keepdims=True)
        v = tf.reduce_mean(v, axis=0, keepdims=True)
        normed = (xr - m) * tf.math.rsqrt(v + eps)
        return tf.reshape(normed, [1, h, w, c]) * gamma + beta

    def tf_replicate_pad1(x):
        xh = tf.concat([x[:, :1, :, :], x, x[:, -1:, :, :]], axis=1)
        return tf.concat([xh[:, :, :1, :], xh, xh[:, :, -1:, :]], axis=2)

    def tf_apply_rope_2d(qk, v_cos, v_sin, h_cos, h_sin):
        v, h = tf.split(qk, 2, axis=-1)
        v1, v2 = tf.split(v, 2, axis=-1)
        h1, h2 = tf.split(h, 2, axis=-1)
        v_rot = tf.concat([-v2, v1], axis=-1)
        h_rot = tf.concat([-h2, h1], axis=-1)
        return tf.concat([v * v_cos + v_rot * v_sin, h * h_cos + h_rot * h_sin], axis=-1)

    def tf_interval_gates(W, pfx: str, t_cond, gate_mode: str = "gated"):
        t0, t1 = tf.split(t_cond, 2, axis=-1)  # [B, 1]
        freqs = W[pfx + "ds_freqs"]  # [1, 32]
        a0 = t0 * freqs
        a1 = t1 * freqs
        emb = tf.concat([tf.math.cos(a0), tf.math.sin(a0), tf.math.cos(a1), tf.math.sin(a1)], axis=-1)
        h = tf.nn.silu(tf.matmul(emb, W[pfx + "ds_w0"]) + W[pfx + "ds_b0"])
        s = tf.matmul(h, W[pfx + "ds_w2"]) + W[pfx + "ds_b2"] + 1.0
        s = tf.expand_dims(s, axis=1)  # [B, 1, 3*D]
        if gate_mode == "gated":
            return tf.split(s, 3, axis=-1)
        s_a, s_m = tf.split(s, 2, axis=-1)
        return s_a, s_m, None

    def tf_mlp_block(h2, W, pfx: str, bm: dict[str, Any]):
        if bm["is_swiglu"]:
            w12 = tf.matmul(h2, W[pfx + "w12_w"]) + W[pfx + "w12_b"]
            u1, u2 = tf.split(w12, 2, axis=-1)
            return tf.matmul(tf.nn.silu(u1) * u2, W[pfx + "w3_w"]) + W[pfx + "w3_b"]
        fh = tf.matmul(h2, W[pfx + "fc1_w"]) + (W[pfx + "fc1_b"] if bm["has_ffn_bias"] else 0.0)
        fh = tf.nn.gelu(fh, approximate=False)
        return tf.matmul(fh, W[pfx + "fc2_w"]) + (W[pfx + "fc2_b"] if bm["has_ffn_bias"] else 0.0)

    def tf_run_attn_block(x, W, pfx: str, bm: dict[str, Any], *, batch: int, n_tok: int, dim: int, heads: int, rope_tables=None, t_cond=None, gate_mode: str = "none", head_chunks: int = 1):
        hdim = dim // heads
        s_attn = s_mlp = s_out = None
        if bm["has_depth_scale"] and t_cond is not None and gate_mode != "none":
            s_attn, s_mlp, s_out = tf_interval_gates(W, pfx, t_cond, gate_mode)

        h = tf_layernorm(x, W[pfx + "ln1_w"], W[pfx + "ln1_b"], bm["ln1_eps"])
        qkv = tf.matmul(h, W[pfx + "qkv_w"])
        q, k, v = tf.split(qkv, 3, axis=-1)
        if bm["has_qkv_bias"]:
            q = q + W[pfx + "q_b"]
            k = k + W[pfx + "k_b"]
            v = v + W[pfx + "v_b"]

        q = tf.transpose(tf.reshape(q, [batch, n_tok, heads, hdim]), [0, 2, 1, 3])
        k = tf.transpose(tf.reshape(k, [batch, n_tok, heads, hdim]), [0, 2, 1, 3])
        v = tf.transpose(tf.reshape(v, [batch, n_tok, heads, hdim]), [0, 2, 1, 3])

        if bm["has_qk_norm"]:
            q = tf_layernorm(q, W[pfx + "qn_w"], W[pfx + "qn_b"], bm["qk_norm_eps"])
            k = tf_layernorm(k, W[pfx + "kn_w"], W[pfx + "kn_b"], bm["qk_norm_eps"])

        if rope_tables is not None:
            vc, vs, hc, hs = rope_tables
            q = tf_apply_rope_2d(q, vc, vs, hc, hs)
            k = tf_apply_rope_2d(k, vc, vs, hc, hs)

        scale = float(hdim ** -0.5)
        if head_chunks == 1:
            av = tf.matmul(tf.nn.softmax(tf.matmul(q * scale, k, transpose_b=True), axis=-1), v)
        else:
            qs = tf.split(q * scale, head_chunks, axis=1)
            ks = tf.split(k, head_chunks, axis=1)
            vs = tf.split(v, head_chunks, axis=1)
            av = tf.concat([tf.matmul(tf.nn.softmax(tf.matmul(qc, kc, transpose_b=True), axis=-1), vc) for qc, kc, vc in zip(qs, ks, vs)], axis=1)

        av = tf.reshape(tf.transpose(av, [0, 2, 1, 3]), [batch, n_tok, dim])
        ao = tf.matmul(av, W[pfx + "proj_w"])
        if bm["has_proj_bias"]:
            ao = ao + W[pfx + "proj_b"]
        if bm["has_ls1"]:
            ao = ao * W[pfx + "ls1"]
        if s_attn is not None:
            ao = ao * s_attn
        x = x + ao

        h2 = tf_layernorm(x, W[pfx + "ln2_w"], W[pfx + "ln2_b"], bm["ln2_eps"])
        mo = tf_mlp_block(h2, W, pfx, bm)
        if bm["has_ls2"]:
            mo = mo * W[pfx + "ls2"]
        if s_mlp is not None:
            mo = mo * s_mlp
        x = x + mo
        if s_out is not None:
            x = x * s_out
        return x

    def tf_persistent_memory_block(local_x, mem_x, W, pfx: str, bm: dict[str, Any], *, local_tok: int, mem_tok: int, dim: int, heads: int, t_cond, gate_mode: str = "gated", head_chunks: int = 4):
        """LoopViM Gather-and-Broadcast persistent memory global attention in <=4D ops."""
        hdim = dim // heads
        s_attn, s_mlp, s_out = tf_interval_gates(W, pfx, t_cond, gate_mode)
        comb = tf.concat([local_x, mem_x], axis=1)  # [1, local_tok + mem_tok, dim]
        normed = tf_layernorm(comb, W[pfx + "ln1_w"], W[pfx + "ln1_b"], bm["ln1_eps"])
        nx, nm = tf.split(normed, [local_tok, mem_tok], axis=1)

        qkv = tf.matmul(nx, W[pfx + "qkv_w"])
        q, k, v = tf.split(qkv, 3, axis=-1)
        mq = tf.matmul(nm, W[pfx + "mq_w"])
        mk = tf.matmul(nm, W[pfx + "mk_w"])
        if bm["has_qkv_bias"]:
            q = q + W[pfx + "q_b"]
            k = k + W[pfx + "k_b"]
            v = v + W[pfx + "v_b"]
            mq = mq + W[pfx + "q_b"]
            mk = mk + W[pfx + "k_b"]

        q = tf.transpose(tf.reshape(q, [1, local_tok, heads, hdim]), [0, 2, 1, 3])
        k = tf.transpose(tf.reshape(k, [1, local_tok, heads, hdim]), [0, 2, 1, 3])
        v = tf.transpose(tf.reshape(v, [1, local_tok, heads, hdim]), [0, 2, 1, 3])
        mq = tf.transpose(tf.reshape(mq, [1, mem_tok, heads, hdim]), [0, 2, 1, 3])
        mk = tf.transpose(tf.reshape(mk, [1, mem_tok, heads, hdim]), [0, 2, 1, 3])

        if bm["has_qk_norm"]:
            q = tf_layernorm(q, W[pfx + "qn_w"], W[pfx + "qn_b"], bm["qk_norm_eps"])
            k = tf_layernorm(k, W[pfx + "kn_w"], W[pfx + "kn_b"], bm["qk_norm_eps"])
            mq = tf_layernorm(mq, W[pfx + "qn_w"], W[pfx + "qn_b"], bm["qk_norm_eps"])
            mk = tf_layernorm(mk, W[pfx + "kn_w"], W[pfx + "kn_b"], bm["qk_norm_eps"])

        scale = float(hdim ** -0.5)
        # Gather: mem_vals = softmax(mq @ k^T) @ v  ([1, heads, mem_tok, hdim])
        mqs = tf.split(mq * scale, head_chunks, axis=1)
        ks = tf.split(k, head_chunks, axis=1)
        vs = tf.split(v, head_chunks, axis=1)
        mem_vals = tf.concat([tf.matmul(tf.nn.softmax(tf.matmul(mqc, kc, transpose_b=True), axis=-1), vc) for mqc, kc, vc in zip(mqs, ks, vs)], axis=1)

        # Broadcast: tok_vals = softmax(q @ mk^T) @ mem_vals ([1, heads, local_tok, hdim])
        qs = tf.split(q * scale, head_chunks, axis=1)
        mks = tf.split(mk, head_chunks, axis=1)
        mvs = tf.split(mem_vals, head_chunks, axis=1)
        tok_vals = tf.concat([tf.matmul(tf.nn.softmax(tf.matmul(qc, mkc, transpose_b=True), axis=-1), mvc) for qc, mkc, mvc in zip(qs, mks, mvs)], axis=1)

        ca = tf.concat([tok_vals, mem_vals], axis=2)  # [1, heads, local_tok + mem_tok, hdim]
        ca = tf.reshape(tf.transpose(ca, [0, 2, 1, 3]), [1, local_tok + mem_tok, dim])
        ao = tf.matmul(ca, W[pfx + "proj_w"])
        if bm["has_proj_bias"]:
            ao = ao + W[pfx + "proj_b"]
        if bm["has_ls1"]:
            ao = ao * W[pfx + "ls1"]
        ao = ao * s_attn
        comb = comb + ao

        h2 = tf_layernorm(comb, W[pfx + "ln2_w"], W[pfx + "ln2_b"], bm["ln2_eps"])
        mo = tf_mlp_block(h2, W, pfx, bm)
        if bm["has_ls2"]:
            mo = mo * W[pfx + "ls2"]
        comb = (comb + mo * s_mlp) * s_out
        return tf.split(comb, [local_tok, mem_tok], axis=1)

    return tf_layernorm, tf_groupnorm_nhwc, tf_replicate_pad1, tf_run_attn_block, tf_persistent_memory_block


def _convert_and_verify(tf, litert_cls, tf_mod, concrete_fn, sm_dir: Path, models_dir: Path, stem: str, precision: str) -> dict[str, Any]:
    shutil.rmtree(sm_dir, ignore_errors=True)
    t0 = time.time()
    tf.saved_model.save(tf_mod, str(sm_dir), signatures={"serving_default": concrete_fn})
    sm_s = round(time.time() - t0, 2)
    tf.keras.backend.clear_session()
    gc.collect()

    fname = f"{stem}_{precision}.tflite"
    out_path = models_dir / fname
    t_c = time.time()
    conv = tf.lite.TFLiteConverter.from_saved_model(str(sm_dir), signature_keys=["serving_default"])
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if precision == "fp16":
        conv.target_spec.supported_types = [tf.float16]
    elif precision != "int8":
        raise ValueError(f"Unsupported precision: {precision}")
    tfl_bytes = conv.convert()
    out_path.write_bytes(tfl_bytes)
    conv_s = round(time.time() - t_c, 2)
    del tfl_bytes, conv
    shutil.rmtree(sm_dir, ignore_errors=True)
    gc.collect()

    mb = round(out_path.stat().st_size / 1e6, 2)
    mib = round(out_path.stat().st_size / (1024 * 1024), 2)
    assert mb <= MAX_SHARD_MB, f"{fname} exceeded {MAX_SHARD_MB} MB limit: {mb} MB"

    itp = litert_cls(model_path=str(out_path), num_threads=min(4, os.cpu_count() or 3))
    itp.allocate_tensors()
    ops = sorted({str(d.get("op_name", "UNKNOWN")) for d in itp._get_ops_details()}) if hasattr(itp, "_get_ops_details") else []
    bad_ops = [op for op in ops if op.startswith("Flex") or "Xla" in op or "CUSTOM" in op or op in ("L2_NORMALIZATION", "READ_VARIABLE", "VAR_HANDLE", "GATHER", "IF", "WHILE")]
    assert not bad_ops, f"WebGPU-unsafe/custom ops in {fname}: {bad_ops} (all ops={ops})"
    print(f"[Gate2 LoopViM] {fname:40s}: {mb:6.2f} MB ({mib:6.2f} MiB) | ops={len(ops)} (0 unsafe)", flush=True)
    del itp
    gc.collect()
    return {
        "file": fname,
        "precision": precision,
        "bytes": int(out_path.stat().st_size),
        "mb": mb,
        "mib": mib,
        "sha256": sha256_file(out_path),
        "saved_model_s": sm_s,
        "convert_s": conv_s,
        "unique_ops": ops,
        "unsafe_ops": bad_ops,
    }


def export_one_shard(shard: str, bridge_dir: Path, models_dir: Path, step_precision: str) -> None:
    tf, litert_cls = _setup_cpu_tf()
    tf_ln, tf_gn, tf_rep_pad1, tf_attn, tf_pm = _tf_helpers(tf)
    meta = json.loads((bridge_dir / "meta.json").read_text())
    models_dir.mkdir(parents=True, exist_ok=True)
    sm_dir = bridge_dir / f"sm_{shard}_{step_precision}"
    gate1: dict[str, Any] = {}

    if shard == "encoder":
        refs_npz = np.load(bridge_dir / "pt_refs_4.npz")
        refs4 = {k: refs_npz[k] for k in refs_npz.files}
        refs_npz.close()
        npz_data = np.load(bridge_dir / "encoder.npz")
        W = {k: tf.Variable(npz_data[k], trainable=False, dtype=tf.float32, name=k) for k in npz_data.files}
        npz_data.close()
        em = meta["encoder"]

        class EncoderMod(tf.Module):
            def __init__(self):
                super().__init__()
                self._vars = list(W.values())

            @tf.function(input_signature=[tf.TensorSpec(shape=(1, EXPORT_H, EXPORT_W, 3), dtype=tf.float32, name="image")], autograph=False)
            def __call__(self, image):
                x = (image - W["image_mean"]) * W["image_inv_std"]
                x = tf.nn.conv2d(x, W["patch_proj_w"], strides=[1, PATCH_SIZE, PATCH_SIZE, 1], padding="VALID") + W["patch_proj_b"]
                x = tf.reshape(x, [1, N_PATCHES, EMBED_DIM])
                x = tf.concat([W["cls_token"], x], axis=1) + W["pos_embed"]
                cls_t, patch_t = tf.split(x, [1, N_PATCHES], axis=1)
                x = tf.concat([cls_t, W["reg_tokens"], patch_t], axis=1)
                n_tok = 1 + em["num_reg"] + N_PATCHES
                for bi, bm in enumerate(em["blocks"]):
                    x = tf_attn(x, W, f"eb{bi}_", bm, batch=1, n_tok=n_tok, dim=EMBED_DIM, heads=NUM_HEADS)
                gw, gb = (W["norm_w"], W["norm_b"]) if em["norm_affine"] else (None, None)
                x = tf_ln(x, gw, gb, em["norm_eps"])
                _, patches_out = tf.split(x, [1 + em["num_reg"], N_PATCHES], axis=1)
                return {"patch_tokens": patches_out}

        mod = EncoderMod()
        eager_z0 = np.concatenate([mod(tf.constant(refs4["imgs_nhwc"][s : s + 1]))["patch_tokens"].numpy() for s in range(4)], axis=0)
        cs, ma = cos_sim(eager_z0, refs4["z0_patch"]), float(np.max(np.abs(eager_z0 - refs4["z0_patch"])))
        rel_ma = ma / max(float(np.max(np.abs(refs4["z0_patch"]))), 1.0)
        gate1 = {"cos_sim": round(cs, 7), "max_abs": round(ma, 6), "rel_max_abs": round(rel_ma, 7)}
        print(f"[Gate1 LoopViM] encoder   : {gate1}", flush=True)
        assert cs > 0.9999 and rel_ma < 1e-3, f"encoder Gate 1 failed: {gate1}"
        sg = _convert_and_verify(tf, litert_cls, mod, mod.__call__.get_concrete_function(), sm_dir, models_dir, "loopvim_encoder_378x504", "int8")
        rep_key = "encoder"

    elif shard in ("step_4", "step_16"):
        n_views = 4 if shard == "step_4" else 16
        refs_npz = np.load(bridge_dir / f"pt_refs_{n_views}.npz")
        refs = {k: refs_npz[k] for k in refs_npz.files}
        refs_npz.close()
        npz_data = np.load(bridge_dir / f"step_{n_views}.npz")
        W = {k: tf.Variable(npz_data[k], trainable=False, dtype=tf.float32, name=k) for k in npz_data.files}
        npz_data.close()
        sm = meta["step"]
        mem_len = n_views * (PREFIX_TOKENS + MEM_CAP)
        local_tok = n_views * SEQ_TOKENS

        class StepMod(tf.Module):
            def __init__(self):
                super().__init__()
                self._vars = list(W.values())

            @tf.function(
                input_signature=[
                    tf.TensorSpec(shape=(n_views, SEQ_TOKENS, EMBED_DIM), dtype=tf.float32, name="tokens"),
                    tf.TensorSpec(shape=(1, mem_len, EMBED_DIM), dtype=tf.float32, name="memory"),
                    tf.TensorSpec(shape=(1, 2), dtype=tf.float32, name="t_pair"),
                    tf.TensorSpec(shape=(1,), dtype=tf.float32, name="use_init"),
                ],
                autograph=False,
            )
            def __call__(self, tokens, memory, t_pair, use_init):
                t_frame = tf.tile(t_pair, [n_views, 1])
                rope_t = (W["v_cos"], W["v_sin"], W["h_cos"], W["h_sin"])
                x_fa = tf_attn(
                    tokens, W, "fa_", sm["frame"],
                    batch=n_views, n_tok=SEQ_TOKENS, dim=EMBED_DIM, heads=NUM_HEADS,
                    rope_tables=rope_t, t_cond=t_frame, gate_mode="gated",
                )
                special_tok, patch_tok = tf.split(x_fa, [PREFIX_TOKENS, N_PATCHES], axis=1)
                patches_t = tf.transpose(tf.reshape(patch_tok, [n_views * N_PATCHES, EMBED_DIM]), [1, 0])
                sampled = tf.reshape(tf.transpose(tf.matmul(patches_t, W["sel_mat_right"]), [1, 0]), [n_views, MEM_CAP, EMBED_DIM])
                init_mem = tf.reshape(tf.concat([special_tok, sampled], axis=1), [1, mem_len, EMBED_DIM])
                u = tf.reshape(use_init, [1, 1, 1])
                mem_cur = u * init_mem + (1.0 - u) * memory
                local_flat = tf.reshape(x_fa, [1, local_tok, EMBED_DIM])
                tok_out_flat, mem_out = tf_pm(
                    local_flat, mem_cur, W, "ga_", sm["global"],
                    local_tok=local_tok, mem_tok=mem_len, dim=EMBED_DIM, heads=NUM_HEADS,
                    t_cond=t_pair, gate_mode="gated", head_chunks=4,
                )
                return {"tokens_out": tf.reshape(tok_out_flat, [n_views, SEQ_TOKENS, EMBED_DIM]), "memory_out": mem_out}

        mod = StepMod()
        ts = refs["ts"]
        tp0 = tf.constant(np.array([[float(ts[0]), float(ts[1])]], dtype=np.float32))
        tp1 = tf.constant(np.array([[float(ts[1]), float(ts[2])]], dtype=np.float32))
        zeros_mem = tf.constant(np.zeros((1, mem_len, EMBED_DIM), dtype=np.float32))
        o1 = mod(tf.constant(refs["x_init"]), zeros_mem, tp0, tf.constant(np.array([1.0], np.float32)))
        o2 = mod(o1["tokens_out"], o1["memory_out"], tp1, tf.constant(np.array([0.0], np.float32)))

        cs_x1, ma_x1 = cos_sim(o1["tokens_out"].numpy(), refs["x_step1"]), float(np.max(np.abs(o1["tokens_out"].numpy() - refs["x_step1"])))
        cs_m1 = cos_sim(o1["memory_out"].numpy(), refs["mem_step1"])
        cs_x2, ma_x2 = cos_sim(o2["tokens_out"].numpy(), refs["x_step2"]), float(np.max(np.abs(o2["tokens_out"].numpy() - refs["x_step2"])))
        cs_m2 = cos_sim(o2["memory_out"].numpy(), refs["mem_step2"])
        rel_x2 = ma_x2 / max(float(np.max(np.abs(refs["x_step2"]))), 1.0)
        gate1 = {
            "s1_x_cos": round(cs_x1, 7), "s1_m_cos": round(cs_m1, 7), "s1_max_abs": round(ma_x1, 6),
            "s2_x_cos": round(cs_x2, 7), "s2_m_cos": round(cs_m2, 7), "s2_rel_max": round(rel_x2, 7),
        }
        print(f"[Gate1 LoopViM] {shard:9s} : {gate1}", flush=True)
        assert min(cs_x1, cs_m1, cs_x2, cs_m2) > 0.9999 and rel_x2 < 1e-3, f"{shard} Gate 1 failed: {gate1}"
        sg = _convert_and_verify(tf, litert_cls, mod, mod.__call__.get_concrete_function(), sm_dir, models_dir, f"loopvim_step_{n_views}x378x504", step_precision)
        rep_key = f"{shard}_{step_precision}"

    elif shard == "ray_head":
        refs_npz = np.load(bridge_dir / "pt_refs_4.npz")
        refs4 = {k: refs_npz[k] for k in refs_npz.files}
        refs_npz.close()
        npz_data = np.load(bridge_dir / "ray_head.npz")
        W = {k: tf.Variable(npz_data[k], trainable=False, dtype=tf.float32, name=k) for k in npz_data.files}
        npz_data.close()
        rm = meta["ray_head"]

        class RayHeadMod(tf.Module):
            def __init__(self):
                super().__init__()
                self._vars = list(W.values())

            @tf.function(input_signature=[tf.TensorSpec(shape=(1, SEQ_TOKENS, EMBED_DIM), dtype=tf.float32, name="tokens")], autograph=False)
            def __call__(self, tokens):
                x = tf.matmul(tokens, W["proj_in_w"]) + W["proj_in_b"]
                rope_t = (W["v_cos"], W["v_sin"], W["h_cos"], W["h_sin"])
                for bi, bm in enumerate(rm["blocks"]):
                    x = tf_attn(x, W, f"rb{bi}_", bm, batch=1, n_tok=SEQ_TOKENS, dim=DEC_DIM, heads=DEC_HEADS, rope_tables=rope_t)
                cam_slice, _ = tf.split(x, [1, SEQ_TOKENS - 1], axis=1)
                cam_feat = tf.reshape(cam_slice, [1, DEC_DIM])
                x_ln = tf_ln(x, W["norm_w"], W["norm_b"], rm["norm_eps"])
                _, xn_patch = tf.split(x_ln, [PREFIX_TOKENS, N_PATCHES], axis=1)
                hd = tf.matmul(tf.reshape(xn_patch, [N_PATCHES, DEC_DIM]), W["head_w"]) + W["head_b"]
                hd = tf.transpose(tf.reshape(hd, [N_PATCHES, 6, PATCH_SIZE * PATCH_SIZE]), [0, 2, 1])
                hd = tf.reshape(hd, [1, PATCH_H, PATCH_W, PATCH_SIZE * PATCH_SIZE * 6])
                rays = tf.nn.depth_to_space(hd, block_size=PATCH_SIZE)

                c = tf_ln(cam_feat, W["ch_ln_w"], W["ch_ln_b"], rm["ch_ln_eps"])
                c = tf.nn.relu(tf.matmul(c, W["ch_fc1_w"]) + W["ch_fc1_b"])
                c = tf.nn.relu(tf.matmul(c, W["ch_fc2_w"]) + W["ch_fc2_b"])
                p_raw = tf.matmul(c, W["ch_out_w"]) + W["ch_out_b"]
                p_head, p_tail = tf.split(p_raw, [7, 2], axis=-1)
                pose_enc = tf.concat([p_head, tf.nn.relu(p_tail)], axis=-1)
                return {"rays": rays, "pose_enc": pose_enc}

        mod = RayHeadMod()
        outs_e = [mod(tf.constant(refs4["x_final"][s : s + 1])) for s in range(4)]
        eager_r = np.concatenate([o["rays"].numpy() for o in outs_e], axis=0)
        eager_p = np.concatenate([o["pose_enc"].numpy() for o in outs_e], axis=0)
        csr, mar = cos_sim(eager_r, refs4["rays"]), float(np.max(np.abs(eager_r - refs4["rays"])))
        csp, map_ = cos_sim(eager_p, refs4["pose_enc"]), float(np.max(np.abs(eager_p - refs4["pose_enc"])))
        rel_r = mar / max(float(np.max(np.abs(refs4["rays"]))), 1.0)
        rel_p = map_ / max(float(np.max(np.abs(refs4["pose_enc"]))), 1.0)
        gate1 = {"rays_cos": round(csr, 7), "rays_rel_max": round(rel_r, 7), "pose_cos": round(csp, 7), "pose_rel_max": round(rel_p, 7)}
        print(f"[Gate1 LoopViM] ray_head  : {gate1}", flush=True)
        assert csr > 0.9999 and rel_r < 1e-3 and csp > 0.9999 and rel_p < 1e-3, f"ray_head Gate 1 failed: {gate1}"
        sg = _convert_and_verify(tf, litert_cls, mod, mod.__call__.get_concrete_function(), sm_dir, models_dir, "loopvim_ray_head_378x504", "fp16")
        rep_key = "ray_head"

    elif shard == "depth_head":
        refs_npz = np.load(bridge_dir / "pt_refs_4.npz")
        refs4 = {k: refs_npz[k] for k in refs_npz.files}
        refs_npz.close()
        npz_data = np.load(bridge_dir / "depth_head.npz")
        W = {k: tf.Variable(npz_data[k], trainable=False, dtype=tf.float32, name=k) for k in npz_data.files}
        npz_data.close()
        dm = meta["depth_head"]

        class DepthHeadMod(tf.Module):
            def __init__(self):
                super().__init__()
                self._vars = list(W.values())

            @tf.function(input_signature=[tf.TensorSpec(shape=(1, SEQ_TOKENS, EMBED_DIM), dtype=tf.float32, name="tokens")], autograph=False)
            def __call__(self, tokens):
                x = tf.matmul(tokens, W["proj_in_w"]) + W["proj_in_b"]
                rope_t = (W["v_cos"], W["v_sin"], W["h_cos"], W["h_sin"])
                for bi, bm in enumerate(dm["blocks"]):
                    x = tf_attn(x, W, f"db{bi}_", bm, batch=1, n_tok=SEQ_TOKENS, dim=DEC_DIM, heads=DEC_HEADS, rope_tables=rope_t)
                x_ln = tf_ln(x, W["norm_w"], W["norm_b"], dm["norm_eps"])
                _, xn = tf.split(x_ln, [PREFIX_TOKENS, N_PATCHES], axis=1)
                fm = tf.reshape(xn, [1, PATCH_H, PATCH_W, DEC_DIM])

                uv_keys = ["uv_27x36", "uv_54x72", "uv_108x144"]
                for si, um in enumerate(dm["upsamples"]):
                    fm = tf.concat([fm, W[uv_keys[si]]], axis=-1)
                    fm = tf.nn.depth_to_space(tf.nn.conv2d(fm, W[f"dc_u{si}_ct_w"], strides=1, padding="VALID"), block_size=2) + W[f"dc_u{si}_ct_b"]
                    fm = tf.nn.conv2d(tf_rep_pad1(fm), W[f"dc_u{si}_c1_w"], strides=1, padding="VALID") + W[f"dc_u{si}_c1_b"]
                    for ri, rm_res in enumerate(um["res"], start=1):
                        rp = f"dc_u{si}_r{ri}_"
                        r = tf.nn.relu(tf_gn(fm, W[rp + "gn1_w"], W[rp + "gn1_b"], rm_res["gn1_groups"], rm_res["gn1_eps"]))
                        r = tf.nn.conv2d(tf_rep_pad1(r), W[rp + "cv1_w"], strides=1, padding="VALID") + W[rp + "cv1_b"]
                        r = tf.nn.relu(tf_gn(r, W[rp + "gn2_w"], W[rp + "gn2_b"], rm_res["gn2_groups"], rm_res["gn2_eps"]))
                        r = tf.nn.conv2d(tf_rep_pad1(r), W[rp + "cv2_w"], strides=1, padding="VALID") + W[rp + "cv2_b"]
                        fm = fm + r

                fm = tf.image.resize(fm, [EXPORT_H, EXPORT_W], method="bilinear")
                fm = tf.concat([fm, W["uv_378x504"]], axis=-1)
                fm = tf.nn.relu(tf.nn.conv2d(tf_rep_pad1(fm), W["dc_ob0_w"], strides=1, padding="VALID") + W["dc_ob0_b"])
                raw = tf.nn.conv2d(fm, W["dc_ob2_w"], strides=1, padding="VALID") + W["dc_ob2_b"]  # [1, 378, 504, 2]
                d_raw, c_raw = tf.split(raw, 2, axis=-1)
                depth = tf.math.exp(tf.clip_by_value(tf.reshape(d_raw, [1, EXPORT_H, EXPORT_W]), -50.0, 15.0))
                depth_conf = tf.math.exp(tf.reshape(c_raw, [1, EXPORT_H, EXPORT_W])) + 1.0
                return {"depth": depth, "depth_conf": depth_conf}

        mod = DepthHeadMod()
        outs_e = [mod(tf.constant(refs4["x_final"][s : s + 1])) for s in range(4)]
        eager_d = np.concatenate([o["depth"].numpy() for o in outs_e], axis=0)
        eager_c = np.concatenate([o["depth_conf"].numpy() for o in outs_e], axis=0)
        csd, mad = cos_sim(eager_d, refs4["depth"]), float(np.max(np.abs(eager_d - refs4["depth"])))
        csc, mac = cos_sim(eager_c, refs4["depth_conf"]), float(np.max(np.abs(eager_c - refs4["depth_conf"])))
        rel_d = mad / max(float(np.max(np.abs(refs4["depth"]))), 1.0)
        rel_c = mac / max(float(np.max(np.abs(refs4["depth_conf"]))), 1.0)
        gate1 = {"depth_cos": round(csd, 7), "depth_rel_max": round(rel_d, 7), "conf_cos": round(csc, 7), "conf_rel_max": round(rel_c, 7)}
        print(f"[Gate1 LoopViM] depth_head: {gate1}", flush=True)
        assert csd > 0.9999 and rel_d < 1e-3 and csc > 0.9999 and rel_c < 1e-3, f"depth_head Gate 1 failed: {gate1}"
        sg = _convert_and_verify(tf, litert_cls, mod, mod.__call__.get_concrete_function(), sm_dir, models_dir, "loopvim_depth_head_378x504", "fp16")
        rep_key = "depth_head"

    else:
        raise ValueError(f"Unknown shard: {shard}")

    (bridge_dir / f"report_{rep_key}.json").write_text(json.dumps({"gate1": gate1, "subgraph": sg}, indent=2), encoding="utf-8")


def _eval_one_n_views(
    litert_cls,
    n_views: int,
    steps: int,
    step_precision: str,
    bridge_dir: Path,
    models_dir: Path,
    z0_16_litert: np.ndarray,
    cam_tok: np.ndarray,
    reg_tok: np.ndarray,
    threads: int,
) -> dict[str, Any]:
    refs_npz = np.load(bridge_dir / f"pt_refs_{n_views}.npz")
    refs = {k: refs_npz[k] for k in refs_npz.files}
    refs_npz.close()

    t0 = time.perf_counter()
    z0_patch = z0_16_litert[SESSION2_4_INDICES] if n_views == 4 else z0_16_litert
    cam_all = np.concatenate([cam_tok[0, 0:1], np.repeat(cam_tok[0, 1:2], n_views - 1, axis=0)], axis=0)
    reg_all = np.repeat(reg_tok[0], n_views, axis=0)
    x_cur = np.concatenate([cam_all, reg_all, z0_patch], axis=1).astype(np.float32)

    mem_len = n_views * (PREFIX_TOKENS + MEM_CAP)
    mem_cur = np.zeros((1, mem_len, EMBED_DIM), dtype=np.float32)
    step_path = models_dir / f"loopvim_step_{n_views}x378x504_{step_precision}.tflite"
    itp_step = litert_cls(model_path=str(step_path), num_threads=threads)
    r_step = itp_step.get_signature_runner("serving_default")
    ts = np.linspace(0.0, 1.0, steps).tolist()
    for i in range(steps):
        tp = np.array([[ts[i], ts[i + 1] if i + 1 < steps else 1.0]], dtype=np.float32)
        ui = np.array([1.0 if i == 0 else 0.0], dtype=np.float32)
        so = r_step(tokens=np.ascontiguousarray(x_cur, np.float32), memory=np.ascontiguousarray(mem_cur, np.float32), t_pair=tp, use_init=ui)
        x_cur = np.array(so["tokens_out"], copy=True)
        mem_cur = np.array(so["memory_out"], copy=True)
    del r_step, itp_step
    gc.collect()

    itp_ray = litert_cls(model_path=str(models_dir / "loopvim_ray_head_378x504_fp16.tflite"), num_threads=threads)
    r_ray = itp_ray.get_signature_runner("serving_default")
    ray_list, pose_list = [], []
    for s in range(n_views):
        ro = r_ray(tokens=np.ascontiguousarray(x_cur[s : s + 1], np.float32))
        ray_list.append(np.array(ro["rays"], copy=True))
        pose_list.append(np.array(ro["pose_enc"], copy=True))
    rays = np.concatenate(ray_list, axis=0)
    pose_enc = np.concatenate(pose_list, axis=0)
    del r_ray, itp_ray
    gc.collect()

    itp_dep = litert_cls(model_path=str(models_dir / "loopvim_depth_head_378x504_fp16.tflite"), num_threads=threads)
    r_dep = itp_dep.get_signature_runner("serving_default")
    dep_list, conf_list = [], []
    for s in range(n_views):
        do = r_dep(tokens=np.ascontiguousarray(x_cur[s : s + 1], np.float32))
        dep_list.append(np.array(do["depth"], copy=True))
        conf_list.append(np.array(do["depth_conf"], copy=True))
    depth = np.concatenate(dep_list, axis=0)
    depth_conf = np.concatenate(conf_list, axis=0)
    del r_dep, itp_dep
    gc.collect()

    elapsed_s = round(time.perf_counter() - t0, 2)
    world_pts = rays[..., 3:6] + rays[..., :3] * depth[..., None]

    all_finite = bool(np.all(np.isfinite(rays)) and np.all(np.isfinite(depth)) and np.all(np.isfinite(depth_conf)) and np.all(np.isfinite(pose_enc)) and np.all(np.isfinite(world_pts)))
    z0_cos = cos_sim(z0_patch, refs["z0_patch"])
    x_final_cos = cos_sim(x_cur, refs["x_final"])
    mem_final_cos = cos_sim(mem_cur, refs["mem_final"])
    rays_cos = cos_sim(rays, refs["rays"])
    pose_cos = cos_sim(pose_enc, refs["pose_enc"])
    depth_cos = cos_sim(depth, refs["depth"])
    depth_med_rel = float(np.median(np.abs(depth - refs["depth"]) / np.maximum(np.abs(refs["depth"]), 1e-6)))
    wpts_cos = cos_sim(world_pts, refs["world_points"])
    passed = all_finite and rays_cos >= 0.995 and depth_cos >= 0.995 and depth_med_rel < 0.05 and pose_cos >= 0.995 and wpts_cos >= 0.995
    return {
        "num_views": n_views,
        "steps": steps,
        "step_precision": step_precision,
        "step_file": step_path.name,
        "elapsed_s_post_encode": elapsed_s,
        "all_finite": all_finite,
        "z0_cos_sim": round(z0_cos, 6),
        "x_final_cos_sim": round(x_final_cos, 6),
        "mem_final_cos_sim": round(mem_final_cos, 6),
        "rays_cos_sim": round(rays_cos, 6),
        "pose_enc_cos_sim": round(pose_cos, 6),
        "depth_cos_sim": round(depth_cos, 6),
        "depth_med_rel_err": round(depth_med_rel, 6),
        "world_pts_cos_sim": round(wpts_cos, 6),
        "passed_gate3": passed,
    }


def eval_e2e_phase(bridge_dir: Path, models_dir: Path, output_dir: Path, step_precision: str, steps4: int, steps16: int, auto_fp16_fallback: bool) -> None:
    _, litert_cls = _setup_cpu_tf()
    output_dir.mkdir(parents=True, exist_ok=True)
    refs16 = np.load(bridge_dir / "pt_refs_16.npz")
    imgs16_nhwc = refs16["imgs_nhwc"]
    refs16.close()

    hp = np.load(models_dir / "loopvim_host_params.npz")
    cam_tok = hp["camera_token"].astype(np.float32)
    reg_tok = hp["register_token"].astype(np.float32)
    hp.close()

    threads = int(os.environ.get("LITERT_THREADS", str(min(16, os.cpu_count() or 3))))
    t_enc = time.perf_counter()
    itp_enc = litert_cls(model_path=str(models_dir / "loopvim_encoder_378x504_int8.tflite"), num_threads=threads)
    r_enc = itp_enc.get_signature_runner("serving_default")
    z0_16_litert = np.concatenate(
        [np.array(r_enc(image=np.ascontiguousarray(imgs16_nhwc[s : s + 1], np.float32))["patch_tokens"], copy=True) for s in range(16)],
        axis=0,
    )
    del r_enc, itp_enc
    gc.collect()
    enc16_s = round(time.perf_counter() - t_enc, 2)

    gate3_results: dict[str, Any] = {}
    chosen_prec: dict[int, str] = {}
    script = str(Path(__file__).resolve())
    tf_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    for n_views, steps in [(4, steps4), (16, steps16)]:
        prec = step_precision
        res = _eval_one_n_views(litert_cls, n_views, steps, prec, bridge_dir, models_dir, z0_16_litert, cam_tok, reg_tok, threads)
        print(f"[Gate3 LoopViM S={n_views} {prec}] {res}", flush=True)
        if not res["passed_gate3"] and auto_fp16_fallback and prec == "int8":
            print(f"[Gate3 LoopViM S={n_views}] INT8 drifted over R={steps}; exporting FP16 fallback shard...", flush=True)
            subprocess.run(
                [sys.executable, script, "--phase", "export_one", "--shard", f"step_{n_views}", "--bridge-dir", str(bridge_dir), "--models-dir", str(models_dir), "--step-precision", "fp16"],
                env=tf_env, check=True,
            )
            prec = "fp16"
            res = _eval_one_n_views(litert_cls, n_views, steps, prec, bridge_dir, models_dir, z0_16_litert, cam_tok, reg_tok, threads)
            print(f"[Gate3 LoopViM S={n_views} fp16 fallback] {res}", flush=True)
        gate3_results[f"s{n_views}"] = res
        chosen_prec[n_views] = prec

    # Collect active shard metadata
    shards_rep: dict[str, Any] = {}
    rep_keys = ["encoder", f"step_4_{chosen_prec[4]}", f"step_16_{chosen_prec[16]}", "ray_head", "depth_head"]
    for rk in rep_keys:
        rp = bridge_dir / f"report_{rk}.json"
        if rp.exists():
            shards_rep[rk] = json.loads(rp.read_text(encoding="utf-8"))

    # Update loopvim_host_params.json with winning step files & ref checksums
    hp_json_path = models_dir / "loopvim_host_params.json"
    hp_json = json.loads(hp_json_path.read_text(encoding="utf-8"))
    hp_json["step_files"] = {
        "4": f"loopvim_step_4x378x504_{chosen_prec[4]}.tflite",
        "16": f"loopvim_step_16x378x504_{chosen_prec[16]}.tflite",
    }
    hp_json["ref_gate3"] = gate3_results
    hp_json_path.write_text(json.dumps(hp_json), encoding="utf-8")

    total_mb = round(sum(shards_rep[k]["subgraph"]["mb"] for k in shards_rep), 2)
    all_passed = all(gate3_results[k]["passed_gate3"] for k in ("s4", "s16"))
    report = {
        "model": "Inception3D/LoopViM (loopvim-stage4-conv-final)",
        "height": EXPORT_H,
        "width": EXPORT_W,
        "encode_16view_s": enc16_s,
        "chosen_step_precision": {"s4": chosen_prec[4], "s16": chosen_prec[16]},
        "total_tflite_mb": total_mb,
        "passed_all_gates": all_passed,
        "gate3": gate3_results,
        "shards": shards_rep,
    }
    rep_path = output_dir / "loopvim_export_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Gate3 LoopViM] total_mb={total_mb:.2f} | passed_all_gates={all_passed} | report={rep_path}", flush=True)
    assert all_passed, f"Gate 3 failed! See {rep_path}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "extract_pt", "export_one", "eval_e2e"], default="all")
    parser.add_argument("--shard", choices=list(ALL_SHARDS), default="encoder")
    parser.add_argument("--ckpt", type=Path, default=Path(DEFAULT_CKPT))
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--bridge-dir", type=Path, default=Path("/tmp/loopvim_litert_bridge"))
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--step-precision", choices=["int8", "fp16"], default="int8")
    parser.add_argument("--steps4", type=int, default=DEFAULT_STEPS_MAP[4])
    parser.add_argument("--steps16", type=int, default=DEFAULT_STEPS_MAP[16])
    parser.add_argument("--auto-fp16-fallback", action="store_true")
    args = parser.parse_args()

    if args.phase == "extract_pt":
        extract_pt_phase(args.ckpt, args.sample_dir, args.bridge_dir, args.models_dir, args.steps4, args.steps16)
    elif args.phase == "export_one":
        export_one_shard(args.shard, args.bridge_dir, args.models_dir, args.step_precision)
    elif args.phase == "eval_e2e":
        eval_e2e_phase(args.bridge_dir, args.models_dir, args.output_dir, args.step_precision, args.steps4, args.steps16, args.auto_fp16_fallback)
    else:
        script = str(Path(__file__).resolve())
        subprocess.run([sys.executable, script, "--phase", "extract_pt", "--ckpt", str(args.ckpt), "--sample-dir", str(args.sample_dir), "--bridge-dir", str(args.bridge_dir), "--models-dir", str(args.models_dir), "--steps4", str(args.steps4), "--steps16", str(args.steps16)], check=True)
        tf_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        for sh in ALL_SHARDS:
            subprocess.run([sys.executable, script, "--phase", "export_one", "--shard", sh, "--bridge-dir", str(args.bridge_dir), "--models-dir", str(args.models_dir), "--step-precision", args.step_precision], env=tf_env, check=True)
        fb = ["--auto-fp16-fallback"] if args.auto_fp16_fallback else []
        subprocess.run([sys.executable, script, "--phase", "eval_e2e", "--bridge-dir", str(args.bridge_dir), "--models-dir", str(args.models_dir), "--output-dir", str(args.output_dir), "--step-precision", args.step_precision, "--steps4", str(args.steps4), "--steps16", str(args.steps16), *fb], env=tf_env, check=True)


if __name__ == "__main__":
    main()
