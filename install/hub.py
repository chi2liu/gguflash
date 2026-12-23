# GGUFlash install — Hugging Face downloads.
"""Resolve `--model OWNER/REPO:VARIANT` to a local GGUF file and the matching draft to an exported draft directory.

Uses `huggingface_hub` (see install/requirements.txt), imported lazily so that local-file use needs no extra packages.
Downloads happen only when a repo id is given; local paths never touch the network.
"""
import fnmatch, os, re, sys

from . import families, gguf, paths

def _hf():
    try:
        import huggingface_hub
        return huggingface_hub
    except ImportError:
        raise SystemExit("downloading models needs huggingface_hub (pip install huggingface_hub; a pip install of gguflash includes it); or pass a local .gguf file")

def _download(hf, repo, f, revision):
    try:
        return hf.hf_hub_download(repo, f, revision=revision)
    except RuntimeError as e:                                     # an outdated hf_xet fails on newer storage formats
        if "xet" in str(e).lower() or "cas service" in str(e).lower():
            raise SystemExit(f"download of {repo}/{f} failed in the Xet transfer backend ({e}); upgrade hf_xet (pip install -U hf_xet) or set HF_HUB_DISABLE_XET=1")
        raise

_SHARD = re.compile(r"-\d{5}-of-\d{5}\.gguf$")

def group(pick):
    """The files of the first pick: all shards of a split GGUF, else the file alone."""
    return [x for x in pick if _SHARD.sub("", x) == _SHARD.sub("", pick[0])] if _SHARD.search(pick[0]) else pick[:1]

def resolve_model(spec, revision=None):
    """Local path -> itself.  'OWNER/REPO:VARIANT' -> downloaded GGUF (all shards of the variant; returns the first)."""
    if os.path.exists(os.path.expanduser(spec)): return os.path.expanduser(spec)
    if "/" not in spec: raise SystemExit(f"model not found: {spec}")
    repo, _, variant = spec.partition(":")
    hf = _hf()
    base = None
    try:
        names = [f for f in hf.list_repo_files(repo, revision=revision) if f.endswith(".gguf")]
    except Exception as e:                                         # offline (HF_HUB_OFFLINE=1, no network): use what the local cache holds
        try: base = hf.snapshot_download(repo, revision=revision, local_files_only=True)
        except Exception: raise SystemExit(f"cannot list {repo} ({type(e).__name__}) and it is not in the local Hugging Face cache")
        names = sorted(os.path.relpath(os.path.join(d, f), base) for d, _, fs in os.walk(base) for f in fs if f.endswith(".gguf"))
    pick = sorted(f for f in names if not variant or fnmatch.fnmatch(f.lower(), f"*{variant.lower()}*"))
    exact = [f for f in pick if variant and re.search(rf"[-_./]{re.escape(variant.lower())}(-\d{{5}}-of-\d{{5}})?\.gguf$", f.lower())]
    if exact: pick = exact
    if not variant or "mmproj" not in variant.lower(): pick = [f for f in pick if "mmproj" not in f.lower()] or pick
    if not variant or "dflash" not in variant.lower(): pick = [f for f in pick if not os.path.basename(f).lower().startswith("dflash")] or pick
    pick.sort(key=lambda f: (len(re.sub(r"-\d{5}-of-\d{5}", "", f)), f))     # 'Q4_K_M' picks Qwen3-8B-Q4_K_M.gguf before Qwen3-8B-UD-Q4_K_M.gguf
    if not pick: raise SystemExit(f"no .gguf file matching '{variant}' in {repo}")
    if base: return os.path.join(base, sorted(group(pick))[0])
    print(f"{repo}: {pick[0]}", file=sys.stderr)
    local = None
    for f in sorted(group(pick)):
        p = _download(hf, repo, f, revision); local = local or p
    return local

def _ensure_exported(src, out, kind):
    outsel = out + "sel"
    from .export_draft import export, export_selector, has_selector
    if not (os.path.exists(out + ".bin") and os.path.exists(out + ".manifest")): export(src, out, kind)
    if kind == "dflash2" and has_selector(src) and not (os.path.exists(outsel + ".bin") and os.path.exists(outsel + ".manifest")): export_selector(src, outsel)
    return out

def resolve_draft(model_path, draft=None):
    """Explicit draft prefix wins; a local safetensors directory or 'auto' exports to the draft cache (including DFlash2 selector)."""
    if draft and draft != "auto":
        p = os.path.expanduser(draft)
        if os.path.isdir(p) and os.path.isfile(os.path.join(p, "model.safetensors")):
            import hashlib
            info = gguf.describe(model_path); fam = families.lookup(info["arch"], info["embedding_length"])
            key = "local-" + hashlib.sha1(os.path.abspath(p).encode()).hexdigest()[:12]
            return _ensure_exported(p, os.path.join(paths.draft_dir(key), "draft"), fam.draft_kind if fam else "dflash")
        return p
    info = gguf.describe(model_path); fam = families.lookup(info["arch"], info["embedding_length"])
    if fam is None:
        print(f"no DFlash draft is known for {info['arch']} (hidden {info['embedding_length']}); use --draft PATH", file=sys.stderr); return None
    out = os.path.join(paths.draft_dir(fam.draft_repo), "draft")
    outsel = out + "sel"
    if os.path.exists(out + ".bin") and os.path.exists(out + ".manifest"):
        if fam.draft_kind == "dflash2" and not (os.path.exists(outsel + ".bin") and os.path.exists(outsel + ".manifest")):
            try:
                src = _hf().snapshot_download(fam.draft_repo, allow_patterns=["config.json", "model.safetensors"], local_files_only=True)
                from .export_draft import export_selector, has_selector
                if has_selector(src): export_selector(src, outsel)
            except Exception: pass
        return out
    print(f"downloading draft {fam.draft_repo} (license: {fam.draft_license}) and exporting it to {out}.bin", file=sys.stderr)
    src = _hf().snapshot_download(fam.draft_repo, allow_patterns=["config.json", "model.safetensors"])
    from .export_draft import export, export_selector, has_selector
    export(src, out, fam.draft_kind)
    if fam.draft_kind == "dflash2" and has_selector(src): export_selector(src, outsel)
    return out
