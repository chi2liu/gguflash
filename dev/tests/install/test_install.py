"""Unit tests for the launcher helpers (no GPU, no network): GGUF header reader, family table, draft export layout name list."""
import importlib.util, os, struct, tempfile, unittest

from unittest import mock

from install import families, gguf, gpu, hub

def _s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b

def make_gguf(path, arch, hidden, blocks):
    kv = [("general.architecture", 8, _s(arch)), ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + _s("a") + _s("b")),
          (f"{arch}.block_count", 4, struct.pack("<I", blocks)), (f"{arch}.embedding_length", 4, struct.pack("<I", hidden))]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)))
        for k, t, v in kv: f.write(_s(k) + struct.pack("<I", t) + v)

class T(unittest.TestCase):
    def test_describe_and_family(self):
        with tempfile.TemporaryDirectory() as d:
            for arch, hidden, fam in (("qwen3", 4096, "8"), ("qwen35", 5120, "27"), ("qwen35moe", 2048, "36")):
                p = os.path.join(d, arch + ".gguf"); make_gguf(p, arch, hidden, 10)
                self.assertEqual(gguf.describe(p), {"arch": arch, "embedding_length": hidden, "block_count": 10})
                self.assertEqual(gguf.family_of(p), fam)
                self.assertEqual(families.lookup(arch, hidden).key, fam)

    def test_unsupported(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.gguf"); make_gguf(p, "llama", 4096, 32)
            with self.assertRaises(SystemExit): gguf.family_of(p)

    def test_not_gguf(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x"); open(p, "wb").write(b"nope")
            with self.assertRaises(ValueError): gguf.read_metadata(p, ["general.architecture"])

    def test_draft_table(self):
        self.assertEqual({f.draft_repo for f in families.FAMILIES}, {"z-lab/Qwen3-8B-DFlash-b16", "incoai/Qwen3.8-27B-DFlash2", "incoai/Qwen3.6-35B-A3B-DFlash2"})

    def test_gguf_pick_shards(self):
        pick = ["Q4_K_M/m-Q4_K_M-00002-of-00002.gguf", "Q4_K_M/m-Q4_K_M-00001-of-00002.gguf", "Q5_K_M/m-Q5_K_M-00001-of-00002.gguf"]
        self.assertEqual(sorted(hub.group(pick)), pick[1::-1])
        self.assertEqual(hub.group(["a.gguf", "b.gguf"]), ["a.gguf"])

    def test_build_choice(self):
        info = lambda cuda, cc: {"error": None, "cuda": cuda, "driver": "x", "gpus": [(0, "GPU", cc, 1 << 34)]}
        with mock.patch.object(gpu, "bundled_binary", lambda b: f"/bin/{b}"), mock.patch.object(gpu, "cublas_dir", lambda b: f"/lib/{b}"):
            self.assertEqual(gpu.choose(info(13000, (9, 0)))[0], "cu13")
            self.assertEqual(gpu.choose(info(12040, (8, 0)))[0], "cu12")             # driver 550: CUDA 12.4
            b, _, _, notes = gpu.choose(info(12080, (12, 0)))
            self.assertEqual(b, "cu12"); self.assertTrue(notes)                       # Blackwell on an old driver: PTX JIT, with a hint
            with self.assertRaises(SystemExit): gpu.choose(info(13000, (7, 5)))    # Turing: unsupported
            with self.assertRaises(SystemExit): gpu.choose(info(11080, (8, 0)))    # driver too old for both builds
        with mock.patch.object(gpu, "bundled_binary", lambda b: f"/bin/{b}"), mock.patch.object(gpu, "cublas_dir", lambda b: "/lib" if b == "cu12" else None):
            self.assertEqual(gpu.choose(info(13000, (9, 0)))[0], "cu12")              # no cuBLAS 13 installed
        with self.assertRaises(SystemExit): gpu.choose({"error": "no NVIDIA driver found", "cuda": 0, "driver": None, "gpus": []})

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "needs numpy")
    def test_export_layout(self):
        import json
        import numpy as np
        from install.export_draft import SafeTensors
        with tempfile.TemporaryDirectory() as d:
            w = (np.arange(32 * 16, dtype=np.float32) / 7).reshape(32, 16)
            u = w.view(np.uint32); bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
            hdr = json.dumps({"w": {"dtype": "BF16", "shape": [32, 16], "data_offsets": [0, bf.nbytes]}}).encode()
            p = os.path.join(d, "m.safetensors"); open(p, "wb").write(struct.pack("<Q", len(hdr)) + hdr + bf.tobytes())
            st = SafeTensors(p)
            self.assertTrue(np.array_equal(st.bf16("w"), bf))
            self.assertTrue(np.allclose(st.f32("w"), w, rtol=1e-2))

    def test_launcher_passes_engine_flags_through(self):
        # engine flags that are prefixes of launcher options (--mode / --model) must reach the engine untouched
        from install.launcher import _split
        a, rest = _split(["--model", "m.gguf", "--mode", "plain", "--list", "p.txt"])
        self.assertEqual(a.model, "m.gguf")
        self.assertEqual(rest, ["--mode", "plain", "--list", "p.txt"])
        a, rest = _split(["--mode", "dflash", "--model", "m.gguf", "--df", "d"])
        self.assertEqual((a.model, a.draft), ("m.gguf", "auto"))
        self.assertEqual(rest, ["--mode", "dflash", "--df", "d"])

if __name__ == "__main__":
    unittest.main()
