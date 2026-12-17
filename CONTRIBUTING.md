# Contributing

Thanks for helping. The one rule that matters: **output must not depend on how the engine is scheduled.** Speculative decoding must produce exactly
the tokens of plain decoding (greedy and sampled), a batched row must equal the same sequence run alone, and a refactor must not change a single output byte.
Read [docs/internals.md](docs/internals.md) (determinism rules) before touching kernels.

## Build and test

```
make ARCH=sm_90 -j4                       # or sm_120, sm_89
GF_DATA=/path/to/data GF_NEW=./gguflash GF_REF8=... GF_REF27=... GF_REF36=... dev/tests/engine/regress.sh eq
python3 -m unittest discover -s dev/tests/install -t .     # no GPU needed
```

The full gate is described in [docs/validate.md](docs/validate.md). A change to a kernel, a repack, or the launch order needs a clean gate run against a binary built from
the parent commit; paste the summary in the pull request.

## Layout

`runtime/` engine (C++/CUDA), `server/` HTTP front end (Python, standard library only), `install/` launcher, downloads and draft export, `dev/` tests, benchmarks and tools, `docs/`.
One op or kernel family per header; shared code lives in `runtime/cuda/kernels/{common,shared}` and is templated on the model shape rather than copied per family.

## Style

* Keep reductions in a fixed order and recurrence arithmetic explicit (`__fmaf_rn`, `__fmul_rn`); every kernel, including tiny ones, calls `pdl_wait()` before reading its inputs.
* New environment switches use the `GGUFLASH_` prefix and are listed in `docs/flags.md`.
* No machine-specific paths, host names or credentials in the repository; scripts take their locations from environment variables (`GF_DATA`, `GF_BIN`, `GF_GPU`, `LLAMA_SERVER`).
* Python: standard library for the server; `install/` may import `huggingface_hub`, `torch`, `safetensors` lazily.

## Licensing

By contributing you agree that your contribution is licensed under the Apache License 2.0 (see `LICENSE`). Do not paste code from other projects unless its license allows it, and add it to `THIRD_PARTY_NOTICES`.
