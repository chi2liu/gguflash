# GGUFlash install — GPU / driver probe and the choice between the bundled CUDA builds.
"""Which engine binary to run.

A pip install carries one or two prebuilt engines under gguflash/bin/<build>/gguflash:

  cu12  CUDA 12 toolkit, SASS for sm_80 / sm_86 / sm_89 / sm_90a plus compute_90 PTX, cuBLAS from nvidia-cublas-cu12
        (driver >= 525 through CUDA minor-version compatibility)
  cu13  CUDA 13 toolkit, adds native sm_120 (Blackwell), cuBLAS from nvidia-cublas (pip install "gguflash[cu13]"; driver >= 580)

The driver and the GPUs are read through libcuda (ctypes, no nvidia-smi needed).  GGUFLASH_CUDA=cu12|cu13 forces a build.
"""
import ctypes, glob, os, re

MIN_CC = (8, 0)
BUILDS = {   # build -> (CUDA driver API version it needs, cuBLAS soname, nvidia wheel sub-directories that may hold it)
    "cu13": (13000, "libcublas.so.13", ["cu13/lib", "cublas/lib"]),
    "cu12": (12000, "libcublas.so.12", ["cublas/lib"]),
}
PREFERENCE = ["cu13", "cu12"]
MIN_DRIVER = {"cu12": "525", "cu13": "580"}

def package_root():
    """Directory holding install/ and server/ (the repository root, or site-packages/gguflash in a wheel)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def bundled_binary(build):
    p = os.path.join(package_root(), "bin", build, "gguflash")
    return p if os.path.isfile(p) and os.access(p, os.X_OK) else None

def bundled_tool(name):
    p = os.path.join(package_root(), "bin", name)
    return p if os.path.isfile(p) and os.access(p, os.X_OK) else None

def _nvidia_dirs():
    try:
        import importlib.util
        spec = importlib.util.find_spec("nvidia")
        return list(spec.submodule_search_locations) if spec and spec.submodule_search_locations else []
    except Exception:
        return []

def cublas_dir(build):
    """Directory with the cuBLAS this build links against: the nvidia-cublas wheel first, then the system library path."""
    _, soname, subdirs = BUILDS[build]
    for base in _nvidia_dirs():
        for sub in subdirs:
            d = os.path.join(base, sub)
            if os.path.exists(os.path.join(d, soname)): return d
    for d in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) + ["/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"] + sorted(glob.glob("/usr/local/cuda-*/lib64")):
        if d and os.path.exists(os.path.join(d, soname)): return d
    return None

def cublas_version(build):
    """'12.9.1' style version of the cuBLAS found for a build (loads the library), or None."""
    d = cublas_dir(build)
    if not d: return None
    try:
        lib = ctypes.CDLL(os.path.join(d, BUILDS[build][1]))
        v = [ctypes.c_int() for _ in range(3)]
        for i in range(3): lib.cublasGetProperty(i, ctypes.byref(v[i]))
        return ".".join(str(x.value) for x in v)
    except Exception:
        return None

def driver_version_string():
    try:
        m = re.search(r"Kernel Module\s+(?:for \S+\s+)?([\d.]+)", open("/proc/driver/nvidia/version").read())
        return m.group(1) if m else None
    except OSError:
        return None

def probe():
    """{'error': str|None, 'cuda': int (driver API version, 12040 = 12.4), 'driver': '550.144.03', 'gpus': [(index, name, (major, minor), bytes)]}"""
    out = {"error": None, "cuda": 0, "driver": driver_version_string(), "gpus": []}
    try:
        cu = ctypes.CDLL("libcuda.so.1")
    except OSError:
        out["error"] = "no NVIDIA driver found (libcuda.so.1 cannot be loaded)"; return out
    v = ctypes.c_int()
    if cu.cuDriverGetVersion(ctypes.byref(v)) == 0: out["cuda"] = v.value
    r = cu.cuInit(0)
    if r != 0:
        out["error"] = {100: "no CUDA-capable GPU is visible (check CUDA_VISIBLE_DEVICES)", 999: "the CUDA driver failed to initialise"}.get(r, f"cuInit failed with error {r}")
        return out
    n = ctypes.c_int(); cu.cuDeviceGetCount(ctypes.byref(n))
    for i in range(n.value):
        dev = ctypes.c_int(); cu.cuDeviceGet(ctypes.byref(dev), i)
        name = ctypes.create_string_buffer(256); cu.cuDeviceGetName(name, 256, dev)
        ma, mi = ctypes.c_int(), ctypes.c_int()
        cu.cuDeviceGetAttribute(ctypes.byref(ma), 75, dev); cu.cuDeviceGetAttribute(ctypes.byref(mi), 76, dev)
        mem = ctypes.c_size_t(); cu.cuDeviceTotalMem_v2(ctypes.byref(mem), dev)
        out["gpus"].append((i, name.value.decode(errors="replace"), (ma.value, mi.value), mem.value))
    return out

def cuda_str(v):
    return f"{v // 1000}.{(v % 1000) // 10}" if v else "unknown"

def choose(info, cc=None):
    """(build, binary, cublas directory, notes) for the GPU with compute capability `cc` (default: the first visible GPU).
    Raises SystemExit with an explanation when nothing can run."""
    if info["error"]: raise SystemExit(f"gguflash: {info['error']}")
    if not info["gpus"]: raise SystemExit("gguflash: no CUDA-capable GPU is visible (check CUDA_VISIBLE_DEVICES)")
    cc = cc or info["gpus"][0][2]
    if cc < MIN_CC:
        raise SystemExit(f"gguflash: compute capability {cc[0]}.{cc[1]} is not supported; GGUFlash needs {MIN_CC[0]}.{MIN_CC[1]} or newer "
                         "(A100/A10/A30, RTX 30xx/40xx/50xx, L4/L40S, H100/H200, RTX PRO 6000)")
    builds = [b for b in PREFERENCE if bundled_binary(b)]
    forced = os.environ.get("GGUFLASH_CUDA")
    if forced:
        if forced not in BUILDS: raise SystemExit(f"gguflash: GGUFLASH_CUDA must be one of {', '.join(BUILDS)}")
        if forced not in builds: raise SystemExit(f"gguflash: GGUFLASH_CUDA={forced}, but that build is not installed")
        builds = [forced]
    if not builds: raise SystemExit("gguflash: no bundled engine binary found (a source checkout runs ./gguflash; set GGUFLASH_BIN)")
    notes, why = [], []
    for b in builds:
        need, soname, _ = BUILDS[b]
        if info["cuda"] < need:
            why.append(f"{b} needs a driver >= {MIN_DRIVER[b]} (CUDA {cuda_str(need)}); this driver supports CUDA {cuda_str(info['cuda'])}"); continue
        d = cublas_dir(b)
        if not d:
            why.append(f"{b}: {soname} not found" + (" (pip install \"gguflash[cu13]\")" if b == "cu13" else " (pip install nvidia-cublas-cu12)")); continue
        if b == "cu12" and cc[0] >= 10:
            notes.append(f"compute capability {cc[0]}.{cc[1]} runs the cu12 build through PTX JIT (slow first start); "
                         "pip install \"gguflash[cu13]\" for native Blackwell kernels (driver >= 580)")
        return b, bundled_binary(b), d, notes
    raise SystemExit("gguflash: no bundled build can run here:\n  " + "\n  ".join(why))

def library_env(cublas_lib_dir, env=None):
    """Environment with the cuBLAS directory on LD_LIBRARY_PATH (the binaries also carry an RPATH to the nvidia wheels; this covers other layouts)."""
    env = dict(os.environ if env is None else env)
    if cublas_lib_dir:
        env["LD_LIBRARY_PATH"] = cublas_lib_dir + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env
