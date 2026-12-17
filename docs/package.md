# Building, installing and deploying

## Build

Needs nvcc from CUDA 12.4 or newer (driver >= 550; with cuBLAS >= 12.5 the MoE fallback prefill uses the grouped GEMM, with 12.4 one GEMM per expert group; tested with 12.x on sm_90 and 13.0 on sm_120), a C++17 host compiler with OpenMP, and cuBLAS.

```
make                      # sm_90 (H100), compiled as sm_90a (enables the wgmma MoE prefill)  ->  ./gguflash   (objects in build/sm_90)
make ARCH=sm_120 -j4      # RTX PRO 6000 Blackwell
make ARCH=sm_89  -j4      # RTX 40xx / L40S / L4
make ARCH=sm_80  -j4      # A100
make CUDA_HOME=/usr/local/cuda-13.0
make ARCH=cu12 -j4        # fat release build (sm_80/86/89/90a + compute_90 PTX), as packed into the wheel; ARCH=cu13 adds sm_120
```

`ARCH` is passed to `-arch`, `NVCC` / `CUDA_HOME` select the compiler, `NVFLAGS` overrides the flag set. A build takes about 20 seconds per family (parallel with `-j4`).
Any header change rebuilds all families.

## Command line (`gguflash ...`, or `python3 -m install ...` in a checkout)

| command | what it does |
|---|---|
| `serve --model FILE.gguf\|OWNER/REPO:VARIANT [--draft auto\|PREFIX] [--mmproj FILE\|OWNER/REPO:PATTERN] [server options]` | start the HTTP server ([server.md](server.md)); a repo id downloads the GGUF into the Hugging Face cache, `--draft auto` downloads and exports the matching draft once |
| `run --model M [--draft auto\|PREFIX] --prompt TEXT` | one prompt, plain and speculative side by side with an equality check |
| `bench --model M --list FILE [engine flags]` | engine `--list` throughput run |
| `check` | environment report: GPU, driver, installed builds, chosen build, cuBLAS, tokenizer, Hugging Face cache; exit status 1 if nothing can run |
| `check --model M --ids IDS --check REF` | teacher-forced comparison against reference tokens |

`GGUFLASH_BIN` forces an engine binary, `GGUFLASH_CUDA=cu12|cu13` forces one of the bundled builds, `GGUFLASH_CACHE` sets the draft cache (default
`~/.cache/gguflash`), `LLAMA_SERVER` the tokenizer sidecar, `HF_HOME` / `HF_HUB_OFFLINE` the usual Hugging Face cache settings (a repo id that is already
cached resolves offline). The draft exporter needs numpy only: `python3 -m install.export_draft --kind dflash2 DRAFT_DIR OUT_PREFIX` (kind `dflash` for the
8B draft) writes `OUT_PREFIX.bin` and `.manifest`; in a pip install it is `python3 -m gguflash.install.export_draft`.

## pip wheel

`pip install gguflash` installs one wheel, `gguflash-<version>-py3-none-manylinux_2_28_x86_64.whl` (about 28 MB), with:

| path in site-packages | contents |
|---|---|
| `gguflash/install/`, `gguflash/server/` | the launcher and the HTTP front end (the `install/` and `server/` directories of the repository); console script `gguflash` |
| `gguflash/bin/cu12/gguflash` | CUDA 12.6 build: SASS for sm_80, sm_86, sm_89, sm_90a plus compute_90 PTX, static cudart, RPATH `$ORIGIN/../../../nvidia/cublas/lib` |
| `gguflash/bin/cu13/gguflash` | CUDA 13.0 build: the same plus sm_120, RPATH `$ORIGIN/../../../nvidia/cu13/lib` |
| `gguflash/bin/llama-server` | CPU-only, statically linked llama.cpp `llama-server`: the tokenizer / chat-template sidecar (MIT) |
| `gguflash.libs/` | `libgomp`, grafted by auditwheel |

cuBLAS is not bundled. The wheel depends on `nvidia-cublas-cu12>=12.5` (12.5 is the first cuBLAS with `cublasGemmGroupedBatchedEx`, which the CUDA 12.6
build calls), `numpy` (draft export) and `huggingface_hub` (downloads). Extras: `gguflash[cu13]` adds `nvidia-cublas` (cuBLAS 13) and enables the cu13
build, `gguflash[vision]` adds Pillow for image input.

At start-up the launcher reads the driver and the GPUs through `libcuda` (no `nvidia-smi` needed) and picks a build:

| situation | build |
|---|---|
| compute capability < 8.0, no driver, no visible GPU | none: a clear error (`gguflash check` explains it) |
| driver supports CUDA 13 (>= 580) and cuBLAS 13 is installed (`[cu13]`) | cu13 |
| driver >= 525 (CUDA 12.0; CUDA minor-version compatibility lets the 12.6 build run on older 12.x drivers) | cu12 |
| Blackwell (sm_100 / sm_120) without `[cu13]` | cu12 through PTX JIT of the compute_90 code (a few seconds more on the first start, then cached by the driver); `[cu13]` is recommended |

The launcher also puts the chosen cuBLAS directory first on `LD_LIBRARY_PATH`, so a different system cuBLAS (for example an older CUDA toolkit on
`LD_LIBRARY_PATH`) cannot shadow it; when the nvidia wheel is missing it falls back to a system cuBLAS of the right major version.

Supported: Linux x86_64 with glibc >= 2.28 (RHEL / Rocky / Alma 8+, Ubuntu 20.04+, Debian 10+), Python >= 3.9, NVIDIA driver >= 525 (cu12) or >= 580 (cu13), compute capability >= 8.0.

### Building the release wheel

The release wheel is built inside two pinned `pytorch/manylinux2_28-builder` images, CUDA 12.6 and CUDA 13.0 (the images vLLM and SGLang build
their wheels in). The same command runs on a workstation and in CI:

```
dev/release/build_wheel.sh --out dist                       # clones llama.cpp at the pinned commit
dev/release/build_wheel.sh --out dist --llama-cpp ~/llama.cpp   # or uses a local source tree of that commit
```

It needs only docker. Each engine is compiled in its own image (`make ARCH=cu12`, `make ARCH=cu13`), the CPU `llama-server` sidecar is compiled from
llama.cpp at `LLAMA_CPP_COMMIT` (static, no GPU backend, no OpenMP, baseline x86-64 SIMD), `make leakcheck` rejects any binary that names the
build host, `dev/tools/build_wheel.py` packs the three, and `auditwheel repair` tags the result `manylinux_2_28_x86_64` (glibc 2.28, so RHEL 8 and
its rebuilds are covered) while excluding cuBLAS, which comes from the nvidia wheels. Everything is compiled under `/build` in the container as the
calling user, so no path from the machine that ran the build can end up in a binary. The images are pinned by digest in `build_wheel.sh`.

Checks, in the order CI runs them:

| check | what it rejects |
|---|---|
| `dev/release/check_wheel.py WHEEL --tag vX.Y.Z` | a wrong file name or platform tag, a version that differs from the tag, a wheel over PyPI's 100 MB limit, a missing or non-executable engine or sidecar, an author e-mail in the metadata, any build-host path (`/home/`, `/Users/`, `/mnt/`, `/root/`) in any file; plus any string listed in the file named by `$GGUFLASH_FORBIDDEN_FILE` |
| `twine check --strict` | metadata and a long description that PyPI would not render |
| `dev/release/smoke_test.sh WHEEL` | a wheel that does not install into a fresh virtual environment, a CLI that does not start, an engine with an unresolved shared library (the driver aside), a sidecar that does not start, and on a GPU machine a `gguflash check` that finds no usable engine |

Before publishing, install the wheel into a fresh virtual environment on each GPU class and run `gguflash check`, `gguflash bench` (speculative output
must equal plain output) and one `gguflash serve` request; the release check of 0.1.0 is in [validate.md](validate.md#pip-wheel).

### Releasing

Releases are cut from a version tag and published in two steps, so that nothing reaches PyPI without a person looking at it first.

1. Set `__version__` in `install/launcher.py`, add `docs/release-notes/X.Y.Z.md`, commit, then `git tag vX.Y.Z && git push origin vX.Y.Z`.
2. `.github/workflows/release.yml` builds the wheel with `build_wheel.sh`, runs the three checks above, and attaches the wheel and its `SHA256SUMS` to a
   **draft** GitHub release (not visible to the public). It fails if the tag differs from `__version__` or the release notes are missing.
3. Review the draft, then start `.github/workflows/publish.yml` by hand (Actions, publish, Run workflow, with the tag). It downloads that exact wheel,
   verifies the checksum, runs `check_wheel.py` again, uploads it to PyPI with Trusted Publishing, and publishes the GitHub release.

One-time setup:

* On PyPI, in the project's Publishing settings, add a GitHub trusted publisher: this repository's owner and name, workflow `publish.yml`,
  environment `pypi`. No API token is stored in the repository or in GitHub.
* Optional: a repository secret `GGUFLASH_FORBIDDEN_STRINGS`, one string per line, that the release gate must not find anywhere in the wheel (for
  example names that must never ship). The list stays in the secret, out of the repository.
* Once the repository is public, add required reviewers to the `pypi` environment for a second approval (GitHub offers required reviewers on private
  repositories only on the Enterprise plan).

## Deployment recipes

Single-GPU engine; one process per GPU; scale out with a load balancer that keeps sessions sticky (prefix-cache hits).

| form | state |
|---|---|
| from source (`make`, `python3 -m install serve ...`), bind `127.0.0.1` | available |
| pip wheel with prebuilt multi-arch fatbin and a `gguflash` entry point (`pip install gguflash`) | available (see above) |
| Docker image on `nvidia/cuda:12.x-runtime` (binary + Python front end + sidecar), model cache mounted from the host | not provided yet |
| systemd unit (`Restart=on-failure`, `CUDA_VISIBLE_DEVICES`, drain on SIGTERM) | not provided yet (a unit file is a few lines around `python3 -m install serve`; drain is not implemented) |
| Helm chart with `nvidia.com/gpu: 1`, cache volume, readiness probe on `/health`, `/metrics` | not provided yet |

Driver note: a binary built from source with a newer CUDA toolkit needs a driver of that CUDA major version (within a major version, CUDA minor-version
compatibility applies); the pip wheel carries a CUDA 12 and a CUDA 13 build for this reason.
