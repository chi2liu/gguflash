"""Unit tests for the launcher and server helpers (no GPU, no network)."""
import asyncio, importlib.util, json, os, struct, tempfile, types, unittest

from unittest import mock

from install import families, gguf, gpu, hub
from server.frontend import Server
from server.images import inkling_resize, muse_resize
from server.output import InklingOutputParser, MuseOutputParser, OutputParser, ToolStreamer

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
            for arch, hidden, fam in (("qwen3", 4096, "8"), ("qwen35", 5120, "27"), ("qwen35moe", 2048, "36"), ("muse-glimmer", 6656, "muse"), ("qwen4exp", 2048, "qwen4"), ("inkling2_loop", 2304, "inkling")):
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
        self.assertEqual(
            {f.draft_repo for f in families.FAMILIES},
            {"z-lab/Qwen3-8B-DFlash-b16", "incoai/Qwen3.8-27B-DFlash2", "incoai/Qwen3.6-35B-A3B-DFlash2", "meta-models/Muse-Glimmer-1.5-30B-assistant", "incoai/Qwen4-35B-A3B-DFlash2", "incoai/Inkling-2-Mini-DFlash2"},
        )

    def test_gguf_pick_shards_and_dflash_filter(self):
        pick = ["Q4_K_M/m-Q4_K_M-00002-of-00002.gguf", "Q4_K_M/m-Q4_K_M-00001-of-00002.gguf", "Q5_K_M/m-Q5_K_M-00001-of-00002.gguf"]
        self.assertEqual(sorted(hub.group(pick)), pick[1::-1])
        self.assertEqual(hub.group(["a.gguf", "b.gguf"]), ["a.gguf"])
        fake_hf = mock.MagicMock()
        fake_hf.list_repo_files.return_value = [
            "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
            "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        ]
        fake_hf.hf_hub_download.side_effect = lambda repo, f, revision=None: "/cache/" + f
        with mock.patch.object(hub, "_hf", return_value=fake_hf):
            self.assertEqual(hub.resolve_model("meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K"), "/cache/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
            self.assertEqual(hub.resolve_model("meta-models/Muse-Glimmer-1.5-30B-GGUF:mmproj"), "/cache/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")

    def test_muse_output_parser_and_tool_streamer(self):
        raw = (
            " to=self<|message|>Need weather for Tokyo and count.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking Tokyo weather.<|eom|>"
            '<|start|>assistant to=get_weather<|message|><atem:function_calls>\n'
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Tokyo</atem:parameter>\n'
            '<atem:parameter name="days">3</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eom|>'
            '<|start|>assistant to=get_weather<|message|><atem:function_calls>\n'
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Osaka</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls>'
        )
        p = MuseOutputParser(False); ts = ToolStreamer(); r_out = []; c_out = []; streamed = {}
        for ch in raw:                                                       # 1-char streaming stress test
            for kind, t in p.feed(ch):
                (r_out if kind == "reasoning" else c_out).append(t)
            for d in ts.update(p.tool):
                i = d["index"]
                streamed.setdefault(i, {"name": "", "args": ""})
                if d["function"].get("name"): streamed[i]["name"] += d["function"]["name"]
                if d["function"].get("arguments"): streamed[i]["args"] += d["function"]["arguments"]
        for kind, t in p.feed("", final=True):
            (r_out if kind == "reasoning" else c_out).append(t)
        self.assertEqual("".join(r_out), "Need weather for Tokyo and count.")
        self.assertEqual("".join(c_out), "Checking Tokyo weather.")
        calls = p.tool_calls()
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Tokyo", "days": 3})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"city": "Osaka"})
        self.assertEqual(streamed[0]["name"], "get_weather")
        self.assertEqual(json.loads(streamed[0]["args"]), {"city": "Tokyo", "days": 3})
        self.assertEqual(json.loads(streamed[1]["args"]), {"city": "Osaka"})

        # Direct user-prefilled mode (thinking off)
        p2 = MuseOutputParser(in_user=True)
        segs = []
        for ch in "Direct reply!<|eot|>": segs += p2.feed(ch)
        segs += p2.feed("", final=True)
        self.assertEqual("".join(t for k, t in segs if k == "content"), "Direct reply!")

    def test_muse_resize(self):
        self.assertEqual(muse_resize(280, 560, 1048576), (280, 560))
        h, w = muse_resize(4032, 3024, 1048576)
        self.assertEqual((h % 28, w % 28), (0, 0))
        self.assertLessEqual((h // 28) * (w // 28), 1048576 // 784)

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
        from install.launcher import _split
        a, rest = _split(["--model", "m.gguf", "--mode", "plain", "--list", "p.txt"])
        self.assertEqual(a.model, "m.gguf")
        self.assertEqual(rest, ["--mode", "plain", "--list", "p.txt"])
        a, rest = _split(["--mode", "dflash", "--model", "m.gguf", "--df", "d"])
        self.assertEqual((a.model, a.draft), ("m.gguf", "auto"))
        self.assertEqual(rest, ["--mode", "dflash", "--df", "d"])

    def test_qwen4_sharded_hub_and_output(self):
        fake_hf = mock.MagicMock()
        fake_hf.list_repo_files.return_value = [
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
            "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
            "mmproj-BF16.gguf",
        ]
        downloaded = []
        def dl(repo, f, revision=None):
            downloaded.append(f)
            return "/cache/" + f
        fake_hf.hf_hub_download.side_effect = dl
        with mock.patch.object(hub, "_hf", return_value=fake_hf):
            first = hub.resolve_model("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M")
            self.assertEqual(first, "/cache/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
            self.assertEqual(downloaded, [
                "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
            ])
            mm = hub.resolve_model("unsloth/Qwen4-35B-A3B-GGUF:mmproj-BF16")
            self.assertEqual(mm, "/cache/mmproj-BF16.gguf")
        p_off = OutputParser(in_think=False)
        segs_off = p_off.feed("Fast answer") + p_off.feed("", final=True)
        self.assertEqual([k for k, _ in segs_off], ["content"])
        p_on = OutputParser(in_think=True)
        segs_on = p_on.feed("Step 1</think>\n\n42") + p_on.feed("", final=True)
        self.assertEqual("".join(t for k, t in segs_on if k == "reasoning"), "Step 1")
        self.assertEqual("".join(t for k, t in segs_on if k == "content"), "42")

    def test_inkling_output_parser_and_tool_streamer(self):
        raw = (
            "<|message_model|><|content_thinking|>Check weather in Tokyo and Osaka.<|end_message|>"
            "<|message_model|><|content_text|>Looking up both cities.<|end_message|>"
            '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Tokyo","days":3}}<|end_message|>'
            '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Osaka"}}<|end_message|>'
            "<|content_model_end_sampling|>"
        )
        p = InklingOutputParser(False); ts = ToolStreamer(); r_out = []; c_out = []; streamed = {}
        for ch in raw:
            for kind, t in p.feed(ch):
                (r_out if kind == "reasoning" else c_out).append(t)
            for d in ts.update(p.tool):
                i = d["index"]
                streamed.setdefault(i, {"name": "", "args": ""})
                if d["function"].get("name"): streamed[i]["name"] += d["function"]["name"]
                if d["function"].get("arguments"): streamed[i]["args"] += d["function"]["arguments"]
        for kind, t in p.feed("", final=True):
            (r_out if kind == "reasoning" else c_out).append(t)
        self.assertEqual("".join(r_out), "Check weather in Tokyo and Osaka.")
        self.assertEqual("".join(c_out), "Looking up both cities.")
        calls = p.tool_calls()
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Tokyo", "days": 3})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"city": "Osaka"})
        self.assertEqual(streamed[0]["name"], "get_weather")
        self.assertEqual(json.loads(streamed[0]["args"]), {"city": "Tokyo", "days": 3})
        self.assertEqual(json.loads(streamed[1]["args"]), {"city": "Osaka"})

        # Direct content-prefilled mode (thinking off)
        p2 = InklingOutputParser(in_content=True)
        segs = []
        for ch in "42<|end_message|><|content_model_end_sampling|>": segs += p2.feed(ch)
        segs += p2.feed("", final=True)
        self.assertEqual("".join(t for k, t in segs if k == "content"), "42")

        # Forced tool_choice prefill mode
        p3 = InklingOutputParser(False)
        p3.feed('<|message_model|><|content_thinking|><|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{')
        p3.feed('"city":"Kyoto"}}<|end_message|><|content_model_end_sampling|>', final=True)
        self.assertEqual(json.loads(p3.tool_calls()[0]["function"]["arguments"]), {"city": "Kyoto"})

    def test_inkling_resize(self):
        self.assertEqual(inkling_resize(300, 200, 1048576), (320, 200))
        self.assertEqual(inkling_resize(640, 480, 1048576), (640, 480))
        h, w = inkling_resize(4032, 3024, 1048576)
        self.assertEqual((h % 40, w % 40), (0, 0))
        self.assertLessEqual((h // 40) * (w // 40), 1048576 // 1600)

    def test_inkling_cache_points_across_thinking_effort(self):
        sys_txt = "S" * 48
        sys_block = f"<|begin_of_text|><|message_system|><|content_text|>{sys_txt}<|end_message|>"
        def fake_post(path, d):
            if path == "/apply-template":
                eff = "none" if d.get("chat_template_kwargs", {}).get("enable_thinking") is False else "high"
                return {"prompt": sys_block + f"<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|><|message_model|><|content_thinking|>"}
            if path == "/tokenize":
                return {"tokens": list(d["content"].encode())}
            raise AssertionError(path)
        args = types.SimpleNamespace(family="inkling", served_model_name="inkling", default_temperature=0.6)
        side = types.SimpleNamespace(post=fake_post)
        msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": "Hi"}]
        full_off = list((sys_block + "<|message_system|><|content_text|>Thinking effort level: none<|end_message|><|message_user|><|content_text|>Hi<|end_message|>").encode())
        full_on = list((sys_block + "<|message_system|><|content_text|>Thinking effort level: high<|end_message|><|message_user|><|content_text|>Hi<|end_message|>").encode())
        async def run():
            srv = Server(args, side, None)
            cp_off = await srv.cache_points(msgs, None, {"enable_thinking": False}, full_off)
            cp_on = await srv.cache_points(msgs, None, {"enable_thinking": True}, full_on)
            return cp_off, cp_on
        cp_off, cp_on = asyncio.run(run())
        self.assertEqual(cp_off, [len(sys_block.encode())])
        self.assertEqual(cp_off, cp_on)

if __name__ == "__main__":
    unittest.main()
