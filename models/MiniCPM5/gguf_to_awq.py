#!/usr/bin/env python3
"""Convert a MiniCPM5-15B-A2.5B GGUF checkpoint into an AWQ-format checkpoint.

The output has exactly the tensor names, dtypes and shapes of the AWQ template
checkpoint, so it can be compiled with the already validated AWQ path
(`llm_convert.py -q auto`). Every linear that is quantized in the template is
re-quantized from the dequantized GGUF weights with round-to-nearest int4 and
the template's group size.

Usage:
    gguf_to_awq.py <model.gguf> <awq_template_dir> <out_dir> [--check <bf16_dir>]
"""
import argparse
import json
import os
import re
import shutil
import struct
import sys
from collections import OrderedDict

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from safetensors.torch import save_file

# Nibble i of an int32 holds output index 8 * j + ORDER[i] (tpu-mlir AWQ layout).
ORDER = [0, 2, 4, 6, 1, 3, 5, 7]

TOP_LEVEL = {
    "model.embed_tokens": "token_embd.weight",
    "model.norm": "output_norm.weight",
    "lm_head": "output.weight",
}
COMPONENTS = {
    "input_layernorm": "attn_norm.weight",
    "post_attention_layernorm": "ffn_norm.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
    "mlp.gate": "ffn_gate_inp.weight",
    "mlp.gate.e_score_correction_bias": "exp_probs_b.bias",
    "mlp.shared_experts.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_experts.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_experts.down_proj": "ffn_down_shexp.weight",
}
EXPERTS = {
    "gate_proj": "ffn_gate_exps.weight",
    "up_proj": "ffn_up_exps.weight",
    "down_proj": "ffn_down_exps.weight",
}
DTYPES = {
    "I32": torch.int32,
    "F32": torch.float32,
    "BF16": torch.bfloat16,
}
# dequantized GGUF tensors kept in memory (the 3-D expert tensors are ~670 MB each)
CACHE_SIZE = 8


def parse_header(path):
    """safetensors header: name -> (dtype, shape)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    return {k: v for k, v in head.items() if k != "__metadata__"}


def pack(q):
    """uint8 [..., n] with values 0..15 (n % 8 == 0) -> int32 [..., n/8]."""
    n_packed = q.shape[-1] // 8
    out = np.zeros(q.shape[:-1] + (n_packed,), dtype=np.int64)
    for nib, offset in enumerate(ORDER):
        out |= q[..., np.arange(n_packed) * 8 + offset].astype(np.int64) << (4 * nib)
    return out.astype(np.int32)


def unpack(packed):
    """Inverse of pack(): int32 [..., n/8] -> float32 [..., n] with values 0..15."""
    p = packed.astype(np.int64) & 0xFFFFFFFF
    out = np.zeros(p.shape[:-1] + (p.shape[-1] * 8,), dtype=np.float32)
    for nib, offset in enumerate(ORDER):
        out[..., np.arange(p.shape[-1]) * 8 + offset] = (p >> (4 * nib)) & 0xF
    return out


def quantize_rtn(w, group_size):
    """float32 [out, in] -> (qweight int32 [in, out/8], scales bf16 [in/g, out],
    qzeros int32 [in/g, out/8]) with w = scale * (q - zp)."""
    n_out, n_in = w.shape
    assert n_in % group_size == 0, f"in={n_in} is not divisible by group {group_size}"
    groups = n_in // group_size
    wg = w.reshape(n_out, groups, group_size)
    w_max = wg.max(axis=2)
    w_min = wg.min(axis=2)
    scale = ((w_max - w_min) / 15.0).astype(np.float32)
    # the scale is stored as bf16, so quantize against the bf16 value
    scale = torch.from_numpy(scale).to(torch.bfloat16).to(torch.float32).numpy()
    scale[scale == 0] = 1.0
    zp = np.clip(np.rint(-w_min / scale), 0, 15).astype(np.float32)
    q = np.rint(wg / scale[:, :, None]) + zp[:, :, None]
    q = np.clip(q, 0, 15).astype(np.uint8).reshape(n_out, n_in).T  # [in, out]
    return pack(q), np.ascontiguousarray(scale.T), pack(zp.T.astype(np.uint8))


def roundtrip(qw, sc, qz, group_size):
    """Dequantize the packed int4 weights back to float32 [out, in]."""
    s = np.repeat(sc, group_size, axis=0)
    z = np.repeat(unpack(qz), group_size, axis=0)
    return ((unpack(qw) - z) * s).T


class Weights:
    """GGUF tensors by HF module name."""

    def __init__(self, path):
        self.reader = GGUFReader(path)
        self.index = {t.name: t for t in self.reader.tensors}
        field = self.reader.fields["minicpm5_moe.attention.head_count"]
        self.heads = int(field.parts[-1].tolist()[0])
        self.cache = OrderedDict()

    def raw(self, name):
        """GGUF tensor as float32, dims reversed (llama.cpp stores [out, in])."""
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        tensor = self.index[name]
        arr = dequantize(tensor.data, tensor.tensor_type)
        # ReaderTensor.shape is in ne order ([in, out]); llama.cpp weights are [out, in]
        shape = tuple(int(x) for x in reversed(tensor.shape))
        out = np.asarray(arr, dtype=np.float32).reshape(shape)
        self.cache[name] = out
        if len(self.cache) > CACHE_SIZE:
            self.cache.popitem(last=False)
        return out

    def get(self, base):
        if base in TOP_LEVEL:
            return self.raw(TOP_LEVEL[base])
        m = re.match(r"model\.layers\.(\d+)\.(.+)$", base)
        if not m:
            raise KeyError(f"no GGUF mapping for {base}")
        prefix = f"blk.{int(m.group(1))}."
        rest = m.group(2)
        if rest == "self_attn.q_proj":
            # HF stores query and gate fused per head: for head h, rows
            # [h*2*dim, h*2*dim+dim) are the query and the next dim rows the gate.
            q = self.raw(prefix + "attn_q.weight")
            gate = self.raw(prefix + "attn_gate.weight")
            dim = q.shape[0] // self.heads
            out = np.empty((2 * q.shape[0], q.shape[1]), dtype=np.float32)
            for h in range(self.heads):
                out[h * 2 * dim:h * 2 * dim + dim] = q[h * dim:(h + 1) * dim]
                out[h * 2 * dim + dim:(h + 1) * 2 * dim] = gate[h * dim:(h + 1) * dim]
            return out
        em = re.match(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$", rest)
        if em:
            # [n_expert, n_ff, n_embd] (down: [n_expert, n_embd, n_ff])
            return self.raw(prefix + EXPERTS[em.group(2)])[int(em.group(1))]
        if rest in COMPONENTS:
            return self.raw(prefix + COMPONENTS[rest])
        raise KeyError(f"no GGUF mapping for {base}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("template")
    ap.add_argument("out_dir")
    ap.add_argument("--check", help="bf16 checkpoint dir, for an orientation check")
    ap.add_argument("--group_size", type=int, default=None,
                    help="default: the group size in the template config")
    args = ap.parse_args()

    with open(os.path.join(args.template, "config.json")) as f:
        cfg = json.load(f)
    group_size = args.group_size or int(cfg["quantization_config"]["group_size"])
    template_file = os.path.join(args.template, "model.safetensors")
    header = parse_header(template_file)
    weights = Weights(args.gguf)

    out = {}

    def put(name, t):
        """Store one output tensor after checking it against the template."""
        info = header[name]
        if t.dtype != DTYPES[info["dtype"]] or list(t.shape) != list(info["shape"]):
            raise RuntimeError(f"{name}: got {t.dtype} {tuple(t.shape)}, "
                               f"expected {info['dtype']} {info['shape']}")
        out[name] = t

    def base_of(name):
        """Module name of a tensor name. Only the usual tensor suffixes are
        stripped: `mlp.gate.e_score_correction_bias` is a tensor of its own,
        not a suffix of the router module `mlp.gate`."""
        for suffix in (".qweight", ".scales", ".qzeros", ".weight"):
            if name.endswith(suffix):
                return name[:-len(suffix)], suffix[1:]
        return name, "bias"

    # Plain tensors first. They are cheap, so a wrong name mapping fails within
    # seconds instead of after the expert quantization.
    for name in sorted(header):
        _, suffix = base_of(name)
        if suffix in ("qweight", "scales", "qzeros"):
            continue
        # copy: GGUF data is memory-mapped read-only
        t = torch.from_numpy(np.array(weights.get(base_of(name)[0]), copy=True))
        dtype = DTYPES[header[name]["dtype"]]
        put(name, t if dtype == torch.float32 else t.to(dtype))
    print(f"  plain tensors: {len(out)}", flush=True)

    quantized = 0
    worst = (1.0, "")
    for name in sorted(header):
        base, suffix = base_of(name)
        if suffix != "qweight":
            continue  # scales / qzeros are produced together with the qweight
        w = weights.get(base)
        qw, sc, qz = quantize_rtn(w, group_size)
        back = roundtrip(qw, sc, qz, group_size)
        scale = np.repeat(sc, group_size, axis=0)
        err = float(np.abs(back - w).max())
        # Rounding gives at most half a step. The largest weight of a group
        # can exceed 15 by up to half a step (zero point rounded down) plus
        # the bf16 rounding of the scale (~0.4 % of 15 steps) and is then
        # clipped, so the bound is a bit above half a step.
        bound = float(scale.max()) * 0.6
        if err > bound:
            raise RuntimeError(f"{name}: round-trip error {err:.3g} exceeds {bound:.3g}")
        cos = float((back.ravel() @ w.ravel()) /
                    (np.linalg.norm(back.ravel()) * np.linalg.norm(w.ravel()) + 1e-30))
        if cos < worst[0]:
            worst = (cos, name)
        put(base + ".qweight", torch.from_numpy(qw))
        put(base + ".scales", torch.from_numpy(sc).to(torch.bfloat16))
        put(base + ".qzeros", torch.from_numpy(qz))
        quantized += 1
        if quantized % 1500 == 0:
            print(f"  {len(out)} / {len(header)} tensors", flush=True)

    for name in header:
        if name not in out:
            raise RuntimeError(f"missing tensor {name}")
    print(f"tensors: {len(out)} == template {len(header)}; "
          f"quantized linears: {quantized}; group size {group_size}")
    print(f"round-trip cosine (lowest): {worst[0]:.5f}  [{worst[1]}]")

    if args.check:
        from safetensors import safe_open
        shards = sorted(f for f in os.listdir(args.check) if f.endswith(".safetensors"))
        handles = [safe_open(os.path.join(args.check, f), framework="pt") for f in shards]
        index = {k: h for h in handles for k in h.keys()}
        for base in ("model.layers.3.self_attn.q_proj", "model.layers.3.self_attn.o_proj",
                     "model.layers.3.mlp.experts.5.gate_proj",
                     "model.layers.3.mlp.experts.5.down_proj",
                     "model.layers.3.mlp.shared_experts.up_proj",
                     "model.layers.0.mlp.down_proj", "lm_head"):
            key = base + ".weight"
            if key not in index:
                continue
            ref = index[key].get_tensor(key).to(torch.float32).numpy()
            got = weights.get(base)
            if ref.shape != got.shape:
                raise RuntimeError(f"{base}: GGUF {got.shape} vs bf16 {ref.shape}")
            r = ref.ravel().astype(np.float64)
            g = got.ravel().astype(np.float64)
            cos = float(r @ g / (np.linalg.norm(r) * np.linalg.norm(g) + 1e-30))
            print(f"  vs bf16  {base:44} cos {cos:.5f}")

    os.makedirs(args.out_dir, exist_ok=True)
    save_file(out, os.path.join(args.out_dir, "model.safetensors"))
    for fn in os.listdir(args.template):
        if fn != "model.safetensors":
            shutil.copy(os.path.join(args.template, fn), os.path.join(args.out_dir, fn))
    print(f"saved to {args.out_dir}")


if __name__ == "__main__":
    sys.exit(main())
