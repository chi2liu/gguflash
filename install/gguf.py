# GGUFlash install — minimal GGUF header reader (metadata only, no tensors).
"""Reads the key-value header of a GGUF file far enough to identify the model family."""
import struct

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

def _read_str(f):
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")

def _skip_value(f, t):
    if t in _SCALAR:
        f.seek(struct.calcsize(_SCALAR[t]), 1)
    elif t == 8:
        n, = struct.unpack("<Q", f.read(8)); f.seek(n, 1)
    elif t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        if et in _SCALAR: f.seek(struct.calcsize(_SCALAR[et]) * n, 1)
        else:
            for _ in range(n): _skip_value(f, et)
    else:
        raise ValueError(f"unknown GGUF value type {t}")

def read_metadata(path, keys):
    """Return {key: value} for the requested scalar / string keys (stops early once all are found)."""
    want, out = set(keys), {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF": raise ValueError(f"{path}: not a GGUF file")
        _version, _ntensors, nkv = struct.unpack("<IQQ", f.read(20))
        for _ in range(nkv):
            key = _read_str(f); t, = struct.unpack("<I", f.read(4))
            if key in want and (t in _SCALAR or t == 8):
                out[key] = _read_str(f) if t == 8 else struct.unpack(_SCALAR[t], f.read(struct.calcsize(_SCALAR[t])))[0]
                if len(out) == len(want): break
            else:
                _skip_value(f, t)
    return out

def describe(path):
    """{'arch': ..., 'embedding_length': ..., 'block_count': ...} of a GGUF file."""
    arch = read_metadata(path, ["general.architecture"]).get("general.architecture")
    m = read_metadata(path, [f"{arch}.embedding_length", f"{arch}.block_count"])
    return {"arch": arch, "embedding_length": m.get(f"{arch}.embedding_length"), "block_count": m.get(f"{arch}.block_count")}

def family_of(path):
    """Server family key ('8' = qwen3, '27' = qwen35, '36' = qwen35moe, 'muse' = muse-glimmer, 'qwen4' = qwen4exp, 'inkling' = inkling2_loop) of a GGUF file."""
    arch = describe(path)["arch"]
    try: return {"qwen3": "8", "qwen35": "27", "qwen35moe": "36", "muse-glimmer": "muse", "qwen4exp": "qwen4", "inkling2_loop": "inkling"}[arch]
    except KeyError: raise SystemExit(f"unsupported model architecture '{arch}' (supported: qwen3, qwen35, qwen35moe, muse-glimmer, qwen4exp, inkling2_loop)")
