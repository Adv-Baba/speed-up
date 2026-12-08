"""SOLID Safetensors -> N+1-bit SSD ModelConverter (streams one HF shard at a time)."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import hf_hub_download

from ..q2p1 import HEADER_SIZE
from .base import (
    ConvertConfig,
    ModelConverter,
    fetch_hf_file,
    list_hf_files,
    read_remote_safetensors_keys,
)


def _dequant_mlx(tensors: dict[str, mx.array], prefix: str, bits: int, group_size: int) -> mx.array:
    w = tensors[f"{prefix}.weight"]
    if f"{prefix}.scales" in tensors:
        w = mx.dequantize(
            w,
            tensors[f"{prefix}.scales"],
            tensors.get(f"{prefix}.biases"),
            group_size=group_size,
            bits=bits,
        )
    return w


class SafetensorsModelConverter(ModelConverter):
    """Streams HuggingFace MLX Safetensors MoE shards into a 4 KB-aligned N+1-bit SSD packfile."""

    def convert(self, cfg: ConvertConfig, out_dir: Path) -> Path:
        if not cfg.repo:
            raise ValueError("`repo` is required for Safetensors conversion.")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        assert fetch_hf_file(cfg.repo, "config.json", out_dir / "config.json"), "Failed to fetch config.json"
        assert fetch_hf_file(cfg.repo, "model.safetensors.index.json", out_dir / "model.safetensors.index.json"), "Failed to fetch index"
        for fname in (
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "added_tokens.json",
            "chat_template.jinja",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
        ):
            if not fetch_hf_file(cfg.repo, fname, out_dir / fname):
                fetch_hf_file(cfg.repo, f"tokenizer-compat/{fname}", out_dir / fname)

        cfg_json = json.loads((out_dir / "config.json").read_text())
        tc = cfg_json.get("text_config", cfg_json)
        wm: dict[str, str] = json.loads((out_dir / "model.safetensors.index.json").read_text())["weight_map"]

        actual_shards = set(list_hf_files(cfg.repo, ".safetensors"))
        if actual_shards and not set(wm.values()).issubset(actual_shards):
            print(f"[Index Repair] Stale index detected in {cfg.repo}; rebuilding weight_map from {len(actual_shards)} shards...")
            rebuilt_wm: dict[str, str] = {}
            for sh in sorted(actual_shards):
                for k in read_remote_safetensors_keys(cfg.repo, sh):
                    rebuilt_wm[k] = sh
            wm = rebuilt_wm
            (out_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}, indent=2))

        q_cfg = cfg_json.get("quantization", tc.get("quantization", {"bits": 4, "group_size": 64}))
        src_bits, group_size = q_cfg["bits"], q_cfg["group_size"]

        num_layers = tc["num_hidden_layers"]
        if cfg.max_layers > 0:
            num_layers = min(num_layers, cfg.max_layers)
        num_experts = tc.get("num_experts", tc.get("n_routed_experts"))
        d_model = tc["hidden_size"]
        d_ff = tc["moe_intermediate_size"]

        sample_key = next(
            k for k in wm if ".layers.0." in k and not k.startswith(("mtp.", "model.mtp."))
        )
        layer_root = sample_key.split(".layers.0.")[0] + ".layers."
        total_slots = num_layers * num_experts

        layout, pack_path, header = self.encoder.build_layout_and_header(
            total_slots, d_model, d_ff, out_dir, k_active=cfg.k_active, lsb_rank=cfg.lsb_rank
        )
        print(
            f"[ONE-TIME CONVERSION] {cfg.repo} -> {pack_path.name} ({cfg.bits}, {cfg.k_active}:32)\n"
            f"  {num_layers} layers x {num_experts} experts ({total_slots:,} total) | "
            f"{layout.aligned_bytes / 1e3:.1f} KB/expert | SSD Packfile ~{(HEADER_SIZE + total_slots * layout.aligned_bytes) / 1e9:.2f} GB"
        )

        fd = os.open(str(pack_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        os.pwrite(fd, header, 0)

        layer_shards = [{sh for k, sh in wm.items() if k.startswith(f"{layer_root}{l}.")} for l in range(num_layers)]
        extra_shards = {sh for k, sh in wm.items() if not k.startswith(layer_root)}
        shard_cache: dict[str, tuple[Path, dict[str, mx.array]]] = {}
        dense_weights: dict[str, mx.array] = {}
        t_all = time.perf_counter()

        def _get_shard(sh_name: str) -> dict[str, mx.array]:
            if sh_name not in shard_cache:
                sp = Path(hf_hub_download(cfg.repo, sh_name))
                shard_cache[sh_name] = (sp, mx.load(str(sp)))
            return shard_cache[sh_name][1]

        def _encode_one(item):
            eid, wg_np, wu_np, wd_np = item
            return eid, self.encoder.encode_packet(
                layout, wg_np, wu_np, wd_np, k_active=cfg.k_active, lsb_rank=cfg.lsb_rank
            )

        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            for l in range(num_layers):
                t_l = time.perf_counter()
                lp = f"{layer_root}{l}."
                layer_tensors: dict[str, mx.array] = {}
                for sh in sorted(layer_shards[l]):
                    for k, v in _get_shard(sh).items():
                        if k.startswith(lp):
                            if ".switch_mlp." in k or ".experts." in k:
                                layer_tensors[k] = v
                            else:
                                dense_weights[k] = v

                sw = f"{lp}mlp.switch_mlp"
                exp = f"{lp}mlp.experts"
                if f"{sw}.gate_proj.weight" in layer_tensors:
                    wg_all = _dequant_mlx(layer_tensors, f"{sw}.gate_proj", src_bits, group_size).astype(mx.float32)
                    wu_all = _dequant_mlx(layer_tensors, f"{sw}.up_proj", src_bits, group_size).astype(mx.float32)
                    wd_all = _dequant_mlx(layer_tensors, f"{sw}.down_proj", src_bits, group_size).astype(mx.float32)
                    mx.eval(wg_all, wu_all, wd_all)
                    wg_np, wu_np, wd_np = np.asarray(wg_all), np.asarray(wu_all), np.asarray(wd_all)
                elif f"{exp}.gate_up_proj" in layer_tensors:
                    wgu = layer_tensors[f"{exp}.gate_up_proj"].astype(mx.float32)
                    wd_all = layer_tensors[f"{exp}.down_proj"].astype(mx.float32)
                    mid = wgu.shape[-2] // 2
                    wg_all, wu_all = wgu[:, :mid, :], wgu[:, mid:, :]
                    mx.eval(wg_all, wu_all, wd_all)
                    wg_np, wu_np, wd_np = np.asarray(wg_all), np.asarray(wu_all), np.asarray(wd_all)
                elif f"{exp}.0.gate_proj.weight" in layer_tensors:
                    wg_list, wu_list, wd_list = [], [], []
                    for eid in range(num_experts):
                        ep = f"{exp}.{eid}"
                        wg_list.append(_dequant_mlx(layer_tensors, f"{ep}.gate_proj", src_bits, group_size).astype(mx.float32))
                        wu_list.append(_dequant_mlx(layer_tensors, f"{ep}.up_proj", src_bits, group_size).astype(mx.float32))
                        wd_list.append(_dequant_mlx(layer_tensors, f"{ep}.down_proj", src_bits, group_size).astype(mx.float32))
                    wg_all, wu_all, wd_all = mx.stack(wg_list), mx.stack(wu_list), mx.stack(wd_list)
                    mx.eval(wg_all, wu_all, wd_all)
                    wg_np, wu_np, wd_np = np.asarray(wg_all), np.asarray(wu_all), np.asarray(wd_all)
                else:
                    raise KeyError(
                        f"Unrecognized MoE expert tensor layout in layer {l}. Keys: {sorted(layer_tensors.keys())[:8]}"
                    )

                tasks = [(eid, wg_np[eid], wu_np[eid], wd_np[eid]) for eid in range(num_experts)]
                for eid, pkt in pool.map(_encode_one, tasks):
                    os.pwrite(fd, pkt, HEADER_SIZE + (l * num_experts + eid) * layout.aligned_bytes)

                print(f"  [Layer {l + 1:2d}/{num_layers}] encoded {num_experts} experts in {time.perf_counter() - t_l:.1f}s")

                future = (set().union(*layer_shards[l + 1 :]) if l + 1 < num_layers else set()) | extra_shards
                for sh in list(shard_cache.keys()):
                    if sh not in future:
                        sp, _ = shard_cache.pop(sh)
                        if cfg.delete_shards:
                            try:
                                sp.resolve().unlink(missing_ok=True)
                            except OSError:
                                pass

        for sh in sorted(extra_shards):
            for k, v in _get_shard(sh).items():
                if not k.startswith(layer_root) and not k.startswith(("mtp.", "model.mtp.")):
                    dense_weights[k] = v
            sp, _ = shard_cache.pop(sh)
            if cfg.delete_shards:
                try:
                    sp.resolve().unlink(missing_ok=True)
                except OSError:
                    pass

        os.fsync(fd)
        os.close(fd)

        dense_path = out_dir / "dense_weights.safetensors"
        if not dense_path.exists():
            mx.save_safetensors(str(dense_path), dense_weights)

        print(
            f"\nOne-time conversion complete in {time.perf_counter() - t_all:.1f}s!\n"
            f"  Output Dir:     {out_dir}\n"
            f"  SSD Packfile:   {pack_path} ({pack_path.stat().st_size / 1e9:.2f} GB)\n"
            f"  RAM Dense Core: {dense_path} ({dense_path.stat().st_size / 1e9:.2f} GB)"
        )
        return pack_path
