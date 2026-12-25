# GGUFlash install — export a DFlash draft checkpoint (bf16 safetensors) to the engine's layout.
"""Export a draft checkpoint to the layout read by the engine's bf16 tensor-core GEMV.

Each linear weight W[N][K] becomes [N/16 tiles][K/16 steps][32 lanes][4 regs of 2 x bf16], where lane (g = lane/4, t4 = lane%4) holds
    a0 = W[16t+g][16s+2*t4 .. +1]   a1 = W[16t+g+8][same]   a2 = W[16t+g][16s+8+2*t4 .. +1]   a3 = W[16t+g+8][same]
which is the mma.m16n8k16 A fragment.  Norms (and the DFlash2 convolution base kernels) are written as fp32.  The DFlash2 candidate selector
(codebooks) is exported separately (--kind selector) and is used only with GGUFLASH_SELECTOR=1.

    python3 -m install.export_draft --kind dflash|dflash2 DRAFT_DIR OUT_PREFIX      # writes OUT_PREFIX.bin and OUT_PREFIX.manifest
    python3 -m install.export_draft --kind selector DRAFT_DIR OUT_PREFIXsel      # DFlash2 candidate selector (GGUFLASH_SELECTOR=1)

Needs numpy only (the safetensors file is read directly).  The draft checkpoints are third-party; weights are not part of this repository.
"""
import argparse, json, os, struct

import numpy as np

LAYER_LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
DFLASH2_EXTRA = ["attention_conv.kernel_projection", "mlp_conv.kernel_projection"]
V1_NORMS = ["input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight"]
DFLASH2_VECS = V1_NORMS + ["attention_conv.base_kernel", "mlp_conv.base_kernel"]

_DT = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}

class SafeTensors:
    """Minimal memory-mapped safetensors reader (no torch): bf16 tensors come back as raw uint16 bit patterns."""
    def __init__(self, path):
        with open(path, "rb") as f:
            n, = struct.unpack("<Q", f.read(8)); self.header = json.loads(f.read(n))
        self.base = 8 + n; self.mm = np.memmap(path, dtype=np.uint8, mode="r")
    def _raw(self, name):
        h = self.header[name]
        if h["dtype"] not in _DT: raise ValueError(f"{name}: unsupported dtype {h['dtype']}")
        a, b = h["data_offsets"]
        return self.mm[self.base + a:self.base + b].view(_DT[h["dtype"]]).reshape(h["shape"]), h["dtype"]
    def bf16(self, name):
        """uint16 bf16 bit patterns (fp16 / fp32 sources rounded to nearest even, as torch's .to(bfloat16))."""
        t, dt = self._raw(name)
        if dt == "BF16": return np.ascontiguousarray(t)
        u = t.astype(np.float32).view(np.uint32)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    def f32(self, name):
        t, dt = self._raw(name)
        return (t.astype(np.uint32) << 16).view(np.float32) if dt == "BF16" else t.astype(np.float32)

class _Writer:
    def __init__(self, out_prefix):
        self.blob = open(out_prefix + ".bin", "wb"); self.man = open(out_prefix + ".manifest", "w"); self.off = 0
    def put(self, name, k, N, K, raw):
        pad = (-self.off) % 256; self.blob.write(b"\0" * pad); self.off += pad
        self.man.write(f"{name} {k} {N} {K} {self.off} {len(raw)}\n"); self.blob.write(raw); self.off += len(raw)
    def close(self):
        self.blob.close(); self.man.close(); return self.off

def export(draft_dir, out_prefix, kind):
    cfg = json.load(open(os.path.join(draft_dir, "config.json"))); L = cfg["num_hidden_layers"]
    sd = SafeTensors(os.path.join(draft_dir, "model.safetensors")); w = _Writer(out_prefix + ".tmp")

    def lin(name):
        W = sd.bf16(name); N, K = W.shape
        assert N % 16 == 0 and K % 16 == 0, (name, N, K)
        T, S = N // 16, K // 16
        Wp = W.reshape(T, 2, 8, S, 2, 4, 2).transpose(0, 3, 2, 5, 4, 1, 6)      # t, s, g, t4, kh, rs, e
        w.put(name, "w", N, K, np.ascontiguousarray(Wp).tobytes())

    def vec(name):
        v = sd.f32(name).reshape(-1); w.put(name, "v", v.size, 1, np.ascontiguousarray(v).tobytes())

    for l in range(L):
        p = f"layers.{l}."
        for n in LAYER_LINEARS + (DFLASH2_EXTRA if kind == "dflash2" else []): lin(p + n + ".weight")
        for n in (DFLASH2_VECS if kind == "dflash2" else V1_NORMS): vec(p + n)
    lin("fc.weight"); vec("hidden_norm.weight"); vec("norm.weight")
    off = w.close()
    for ext in (".bin", ".manifest"): os.replace(out_prefix + ".tmp" + ext, out_prefix + ext)      # a cache entry exists only when complete
    return L, off

def has_selector(draft_dir):
    """True when draft_dir/model.safetensors includes DFlash2 candidate_selector weights."""
    p = os.path.join(draft_dir, "model.safetensors")
    return os.path.isfile(p) and "candidate_selector.hidden_projection.weight" in SafeTensors(p).header

def export_selector(draft_dir, out_prefix):
    """DFlash2 candidate selector (used with GGUFLASH_SELECTOR=1; default on for Muse-Glimmer, Qwen4-35B-A3B and Inkling-2-Mini): hidden projection [256, H] as fp32,
    predecessor / successor codebooks [V, 256] as raw bf16. The engine loads it from <draft prefix>sel.bin / .manifest."""
    sd = SafeTensors(os.path.join(draft_dir, "model.safetensors")); w = _Writer(out_prefix + ".tmp")
    W = sd.f32("candidate_selector.hidden_projection.weight"); w.put("hidden_projection", "v", W.shape[0], W.shape[1], np.ascontiguousarray(W).tobytes())
    for n in ["predecessor_codebook", "successor_codebook"]:
        t = sd.bf16("candidate_selector." + n); w.put(n, "raw", t.shape[0], t.shape[1], t.tobytes())
    off = w.close()
    for ext in (".bin", ".manifest"): os.replace(out_prefix + ".tmp" + ext, out_prefix + ext)
    return off

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["dflash", "dflash2", "selector"], required=True, help="selector: the DFlash2 candidate selector only (write it to <draft prefix>sel)")
    ap.add_argument("draft_dir"); ap.add_argument("out_prefix")
    a = ap.parse_args()
    if a.kind == "selector":
        print(f"exported the candidate selector, {export_selector(a.draft_dir, a.out_prefix) / 1e6:.0f} MB"); return
    L, off = export(a.draft_dir, a.out_prefix, a.kind)
    print(f"exported {L} layers, {off / 1e9:.2f} GB")

if __name__ == "__main__":
    main()
