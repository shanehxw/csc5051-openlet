#!/usr/bin/env python3
"""Merge vision-LoRA weights (peft layout) back into a plain hf_ckpt.

The training exporter writes peft-wrapped tensors:

    model...visual.blocks.0.attn.qkv.base_layer.weight
    model...visual.blocks.0.attn.qkv.lora_A.default.weight
    model...visual.blocks.0.attn.qkv.lora_B.default.weight

Serving expects the original layout, so this script computes

    W = base_layer_weight + (alpha / r) * (B @ A)

renames ``*.base_layer.weight`` -> ``*.weight`` (same for bias), drops the
``lora_*`` tensors, and rewrites both shards and ``model.safetensors.index.json``.
Tensors are streamed one shard at a time, so peak RAM stays near one shard.

Usage:
    python merge_lora_export.py \
        --src  /path/to/openlet/outputs/task1_parts_pick_lora/checkpoints/global_step_10000/hf_ckpt \
        --out  /path/to/openlet/outputs/task1_parts_pick_lora/checkpoints/global_step_10000/hf_ckpt_merged \
        --lora_r 8 --lora_alpha 16 \
        --verify_against /path/to/openlet/outputs/task1_parts_pick/checkpoints/global_step_40000/hf_ckpt
"""

import argparse
import glob
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

COPY_SUFFIXES = (
    ".json", ".jinja", ".txt", ".model", ".safetensors.index.json",
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="hf_ckpt written by training (peft layout)")
    p.add_argument("--out", required=True, help="destination hf_ckpt (plain layout)")
    p.add_argument("--lora_r", type=int, required=True)
    p.add_argument("--lora_alpha", type=float, required=True)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--verify_against", default=None,
                   help="optional reference hf_ckpt; compares key sets after merging")
    return p.parse_args()


def load_index(src):
    index_path = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            return json.load(f)
    shards = sorted(glob.glob(os.path.join(src, "*.safetensors")))
    return {"weight_map": {k: os.path.basename(s) for s in shards
                           for k in safe_open(s, framework="pt").keys()}}


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    scale = args.lora_alpha / args.lora_r
    dtype = getattr(torch, args.dtype)

    index = load_index(args.src)
    weight_map = index["weight_map"]

    # ---- pass 1: collect LoRA A/B (tiny) ----
    ab = {}
    for key, shard in weight_map.items():
        if ".lora_A." in key or ".lora_B." in key:
            with safe_open(os.path.join(args.src, shard), framework="pt") as f:
                ab[key] = f.get_tensor(key)
    print(f"[merge] adapter tensors: {len(ab)} ({len(ab) // 2} modules), scale={scale}")

    def split_prefix(key):
        if ".lora_A." in key:
            return key.split(".lora_A.")[0]
        return key.split(".lora_B.")[0]

    merged_delta = {}
    for key, tensor in ab.items():
        prefix = split_prefix(key)
        if ".lora_A." in key:
            merged_delta.setdefault(prefix, {})["A"] = tensor
        else:
            merged_delta.setdefault(prefix, {})["B"] = tensor
    deltas = {}
    for prefix, parts in merged_delta.items():
        if "A" not in parts or "B" not in parts:
            raise RuntimeError(f"incomplete adapter at {prefix}")
        deltas[prefix] = (parts["B"].float() @ parts["A"].float()) * scale
    del ab, merged_delta

    # ---- pass 2: rewrite shards ----
    shards = sorted({os.path.basename(v) for v in weight_map.values()})
    new_weight_map = {}
    applied = 0
    for shard in shards:
        path = os.path.join(args.src, shard)
        out_tensors = {}
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                if ".lora_A." in key or ".lora_B." in key:
                    continue
                if ".base_layer." in key:
                    new_key = key.replace(".base_layer.", ".")
                    prefix = key.rsplit(".base_layer.", 1)[0]
                    tensor = f.get_tensor(key)
                    if key.endswith(".base_layer.weight") and prefix in deltas:
                        delta = deltas[prefix].to(device=tensor.device, dtype=torch.float32)
                        if delta.shape != tensor.shape:
                            raise RuntimeError(
                                f"shape mismatch at {prefix}: {tuple(delta.shape)} vs {tuple(tensor.shape)}")
                        tensor = (tensor.float() + delta).to(dtype)
                        applied += 1
                    else:
                        tensor = tensor.to(dtype) if tensor.is_floating_point() else tensor
                    out_tensors[new_key] = tensor
                else:
                    tensor = f.get_tensor(key)
                    out_tensors[key] = tensor.to(dtype) if tensor.is_floating_point() else tensor
        if not out_tensors:
            continue
        dst = os.path.join(args.out, shard)
        save_file(out_tensors, dst, metadata={"format": "pt"})
        for k in out_tensors:
            new_weight_map[k] = shard
        print(f"[merge] {shard}: {len(out_tensors)} tensors -> {dst}")
        del out_tensors

    if applied != len(deltas):
        raise RuntimeError(f"applied {applied} deltas but had {len(deltas)} adapters")

    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": index.get("metadata", {}), "weight_map": new_weight_map}, f, indent=2)

    for name in os.listdir(args.src):
        if name.endswith(".safetensors") or name == "model.safetensors.index.json":
            continue
        if name.endswith(COPY_SUFFIXES) or "." not in name:
            src_p = os.path.join(args.src, name)
            if os.path.isfile(src_p):
                shutil.copy2(src_p, os.path.join(args.out, name))

    print(f"[merge] applied {applied} LoRA deltas, wrote {len(new_weight_map)} tensors")
    bad = [k for k in new_weight_map if ".lora_" in k or ".base_layer" in k]
    if bad:
        raise RuntimeError(f"leftover peft keys: {bad[:3]}")

    if args.verify_against:
        ref = load_index(args.verify_against)["weight_map"]
        missing = set(ref) - set(new_weight_map)
        extra = set(new_weight_map) - set(ref)
        print(f"[verify] reference keys={len(ref)} merged keys={len(new_weight_map)} "
              f"missing={len(missing)} extra={len(extra)}")
        if missing or extra:
            print("  missing sample:", list(missing)[:3])
            print("  extra sample:", list(extra)[:3])
            raise SystemExit("[verify] FAILED: key sets differ")
        print("[verify] OK: key set matches the reference checkpoint")


if __name__ == "__main__":
    main()
