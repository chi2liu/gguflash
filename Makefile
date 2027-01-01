# GGUFlash build. Needs nvcc (CUDA >= 12.4, driver >= 550; tested with 12.x and 13.0), a C++17 host compiler with OpenMP, and cuBLAS.
#   make                      # default sm_90 (H100): built as sm_90a, which enables the wgmma MoE prefill kernels
#   make ARCH=sm_120          # RTX PRO 6000 Blackwell
#   make ARCH=sm_89 -j4       # RTX 40xx / L40S / L4
#   make ARCH=sm_80 -j4       # A100
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
ARCH      ?= sm_90
BUILD     ?= build/$(ARCH)
comma     := ,
# sm_90 is compiled for the architecture-specific sm_90a target (wgmma, TMA); every other target uses -arch and falls back to FGEMM2 at run time.
# ARCH=cu12 / cu13 are the fat release builds packed by `make wheel` (docs/package.md): SASS for every supported GPU plus compute_90 PTX for newer ones,
# and an RPATH to the cuBLAS of the nvidia-cublas wheels next to the gguflash package (site-packages/gguflash/bin/<build>/gguflash).
FAT12     := -gencode arch=compute_80$(comma)code=sm_80 -gencode arch=compute_86$(comma)code=sm_86 -gencode arch=compute_89$(comma)code=sm_89 \
             -gencode arch=compute_90a$(comma)code=sm_90a -gencode arch=compute_90$(comma)code=compute_90
FAT13     := $(FAT12) -gencode arch=compute_120$(comma)code=sm_120
GENCODE   ?= $(if $(filter cu12,$(ARCH)),$(FAT12),$(if $(filter cu13,$(ARCH)),$(FAT13),$(if $(filter sm_90,$(ARCH)),-gencode arch=compute_90a$(comma)code=sm_90a,-arch=$(ARCH))))
# Fat release builds pack 5-6 GPU architectures; compress every cubin inside the fatbin so both builds + llama-server stay well under PyPI's 100 MB wheel limit.
COMPRESS  := $(if $(filter cu13,$(ARCH)),--compress-mode=size,$(if $(filter cu12,$(ARCH)),-Xfatbin -compress-all,))
RPATH     := $(if $(filter cu12,$(ARCH)),'$$ORIGIN/../../../nvidia/cublas/lib',$(if $(filter cu13,$(ARCH)),'$$ORIGIN/../../../nvidia/cu13/lib:$$ORIGIN/../../../nvidia/cublas/lib'))
# A binary records the paths it was compiled from (__FILE__ strings, and the link line nvcc writes into the fatbin).
# Map them onto a neutral prefix so a published binary never carries the builder's home directory or host paths.
# The CUDA toolkit path is recorded verbatim, so point CUDA12_HOME / CUDA13_HOME at a path that does not name a person.
MAPFROM   ?= $(HOME)
MAPTO     ?= /build
CMAP      := -ffile-prefix-map=$(MAPFROM)=$(MAPTO) -fmacro-prefix-map=$(MAPFROM)=$(MAPTO)
NVCMAP    := -Xcompiler -ffile-prefix-map=$(MAPFROM)=$(MAPTO),-fmacro-prefix-map=$(MAPFROM)=$(MAPTO)
NVFLAGS   ?= -O3 -std=c++17 $(GENCODE) $(COMPRESS) -Xcompiler -fopenmp $(NVCMAP) -I runtime
MODELS    := qwen3 qwen35 qwen35moe muse_glimmer qwen4exp inkling2_loop deepseek41
OBJS      := $(BUILD)/main.o $(BUILD)/gemv_dispatch.o $(foreach m,$(MODELS),$(BUILD)/$(m).o)
HEADERS   := $(shell find runtime -type f ! -name '*.cu' ! -name main.cpp)     # every header: any change rebuilds all model translation units

all: $(BUILD)/gguflash
	@cp -f $(BUILD)/gguflash gguflash.tmp && mv -f gguflash.tmp gguflash

$(BUILD)/gguflash: $(OBJS)
	$(NVCC) $(NVFLAGS) -o $@ $(OBJS) -lcublas $(if $(RPATH),-Xlinker -rpath -Xlinker $(RPATH))

$(BUILD)/main.o: runtime/main.cpp | $(BUILD)
	$(NVCC) $(NVFLAGS) -c -o $@ $<

$(BUILD)/gemv_dispatch.o: runtime/engine/gemv_dispatch.cu $(HEADERS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c -o $@ $<

$(BUILD)/%.o: runtime/model/%.cu $(HEADERS) | $(BUILD)
	$(NVCC) $(NVFLAGS) -c -o $@ $<

$(BUILD):
	mkdir -p $@

# ---- release wheel (docs/package.md): both fat builds + the CPU tokenizer sidecar, checked and tagged by auditwheel ----
CUDA12_HOME ?= /usr/local/cuda-12.6
CUDA13_HOME ?= /usr/local/cuda-13.0
# LLAMA_CPP: a llama.cpp source tree; builds the bundled CPU-only llama-server (empty: the wheel has no sidecar and uses llama-server from PATH)
LLAMA_CPP   ?=
WHEEL_PLAT  ?= manylinux_2_28_x86_64
PYTHON      ?= python3
AUDITWHEEL  ?= auditwheel
CUBLAS_LIBS := libcublas.so.12 libcublasLt.so.12 libcublas.so.13 libcublasLt.so.13

wheel:
	$(MAKE) ARCH=cu12 CUDA_HOME=$(CUDA12_HOME) build/cu12/gguflash
	$(MAKE) ARCH=cu13 CUDA_HOME=$(CUDA13_HOME) build/cu13/gguflash
	$(if $(LLAMA_CPP),$(MAKE) llama-server)
	$(MAKE) leakcheck
	rm -rf build/wheel && $(PYTHON) dev/tools/build_wheel.py --cu12 build/cu12/gguflash --cu13 build/cu13/gguflash \
	    $(if $(LLAMA_CPP),--llama-server build/llama-server/bin/llama-server) -o build/wheel
	$(AUDITWHEEL) repair --plat $(WHEEL_PLAT) $(foreach l,$(CUBLAS_LIBS),--exclude $(l)) -w dist build/wheel/*.whl
	$(AUDITWHEEL) show dist/gguflash-*$(WHEEL_PLAT)*.whl

# CPU-only llama.cpp server used as the tokenizer / chat-template sidecar (no GPU backend, no network fetches at build time). Its C++
# runtime is linked statically, so it needs no particular libstdc++ on the target (RHEL 8 libstdc++ lacks symbols a newer toolset uses).
llama-server:
	cmake -S $(LLAMA_CPP) -B build/llama-server -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_CUDA=OFF \
	    -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF \
	    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_CONNECT=OFF \
	    -DCMAKE_C_FLAGS="$(CMAP)" -DCMAKE_CXX_FLAGS="$(CMAP)" -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc"
	cmake --build build/llama-server --target llama-server -j4
	strip build/llama-server/bin/llama-server

clean:
	rm -rf build gguflash dist
# A published wheel must not name the builder. This fails the release build rather than shipping a home directory.
BINS = build/cu12/gguflash build/cu13/gguflash $(if $(LLAMA_CPP),build/llama-server/bin/llama-server)
leakcheck:
	@bad=$$(strings -a $(BINS) 2>/dev/null | grep -E "/(home|Users|mnt)/" | sort -u | head -5); \
	 if [ -n "$$bad" ]; then \
	   echo "leakcheck FAILED: the binaries name the build host:"; echo "$$bad"; \
	   echo "Build from a path without a user name, and point CUDA12_HOME / CUDA13_HOME / LLAMA_CPP at neutral paths."; exit 1; \
	 fi; echo "leakcheck: no home-directory paths in the binaries"

.PHONY: all clean wheel llama-server leakcheck
