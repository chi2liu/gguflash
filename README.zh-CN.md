# GGUFlash

[English](README.md) | 简体中文

![GGUFlash](docs/assets/banner.svg)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](#环境要求)
[![Platform: Linux / NVIDIA](https://img.shields.io/badge/platform-Linux%20%7C%20NVIDIA-76b900.svg)](#环境要求)
[![CUDA: sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76b900.svg)](#环境要求)
[![Paper: COLING 2027 demo](https://img.shields.io/badge/paper-COLING%202027%20demo-blueviolet.svg)](#引用)

**GGUFlash 是面向 NVIDIA GPU 的量化 GGUF 模型推理引擎，又快又无损。** 它直接读取与 `llama.cpp` 相同的 GGUF 文件、无需转换，并用输出
**与普通解码逐字节一致** 的投机解码突破单流解码的显存带宽瓶颈：在单张 H100 上比 `llama.cpp` 普通解码最快 **9.9 倍**（且全部模型与数据集均超过 `llama.cpp + DFlash 2` **2.02–2.34 倍**）。

GGUFlash 已原生支持 [OpenEvals Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) 上的大部分头部模型——既覆盖多卡榜首家族 `DeepSeek-V4.1-Flash`（包括 `#1 UD-Q2_K_XL`、`#3 UD-IQ2_XXS`、`#4 UD-IQ1_S`、`#6 GSQ-RCO IQ2_XXS` 以及 `UD-IQ1_M`/`UD-Q3_K_XL`/`UD-Q4_K_XL`，基于 `TP=4`/`TP=8` NVLink P2P + DSpark + CPU 零拷贝 Engram），也覆盖单卡头部模型 Qwen4-35B-A3B、Qwen3.6-35B-A3B、Qwen3.8-27B、Muse-Glimmer-1.5-30B 和 Inkling-2-Mini（配合 DFlash 2 块扩散草稿与 OpenAI 兼容服务端，支持前缀缓存、图片输入与并发请求）。投机解码只改变速度，不改变任何别的东西。

## 亮点

- 🏆 **原生覆盖 [OpenEvals Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) 大部分头部模型。** 直接支持总榜前 6 中的 4 个 `DeepSeek-V4.1-Flash` 量化变体（`#1 UD-Q2_K_XL`、`#3 UD-IQ2_XXS`、`#4 UD-IQ1_S`、`#6 GSQ-RCO IQ2_XXS`；在 `4× H100` 上比榜单 `2× H200` `llama.cpp` 快 **6.5–7.4 倍**，`8× H100` 上最高快 **9.1 倍**），同时覆盖单卡头部模型（`Qwen4-35B-A3B`、`Qwen3.6-35B-A3B`、`Qwen3.8-27B`、`Muse-Glimmer-1.5-30B`、`Inkling-2-Mini`）。
- 🔥 **比 `llama.cpp` 最快快 9.9 倍，输出完全不变。** 相对 `llama.cpp` 使用同一份 DFlash 2 草稿模型快 **2.02–2.34 倍**
  （全部模型 × 数据集均超过 2 倍），相对其普通解码快 **2.6–9.9 倍**（26B–35B 单流达 439–1,113 tok/s）。仅普通解码在 H100 上也已比 `llama.cpp` 快 1.26–1.44 倍。
- 🎯 **投机解码逐字节一致，且每一次运行都做了校验。** 在五个模型家族共 3,600 次 H100 基准运行中，3,600 次的投机解码输出与普通解码完全相同——包括贪心与采样，
  以及长达 30K token 的提示。没有质量折衷，也没有近似。
- ⚡ **高速预填充**（对比完全相同的 token 序列；Qwen3.6-35B-A3B：18–26K 对 5.1–7.9K tok/s；Qwen4-35B-A3B：最高 18.3K tok/s；Qwen3.8-27B：6.2–6.7K 对 2.0–2.7K；Muse-Glimmer-1.5-30B：最高 4.1K tok/s；Inkling-2-Mini：48 次循环访问下最高 1.59K tok/s）。
- 🧩 **专为难以加速的模型而做。** Gated DeltaNet 混合模型、逐层嵌入（PLE）+ 4 流 DSV4 超连接 + QSA 稀疏注意力、24 层→48 次循环访问 MoE（含 4 抽头短卷积与分块注意力残差）、128/256 专家 MoE，以及滑动窗口 + 全局注意力混合架构：状态磁带与确定性验证/折叠内核让被拒绝的草稿既不需要撤销、也不需要重算。
- 📦 **直接使用你已有的 GGUF 文件。** 单卡模型支持 Q4_K、Q5_K、Q6_K、Q8_0、IQ4_XS 和 IQ4_NL；`DeepSeek-V4.1-Flash` 引擎内置统一 16 格式 INT8 张量核 `QMat` 后端（`Q8_0`、`MXFP4`、`Q6_K`、`Q5_K`、`Q4_K`、`Q3_K`、`Q2_K`、`IQ4_XS`、`IQ3_XXS/S`、`IQ2_XXS/XS/S`、`IQ1_S/M`、`Q1_0`、`BF16`，覆盖 `UD-Q2_K_XL`、`UD-IQ2_XXS`、`UD-IQ1_S`、`GSQ-RCO IQ2_XXS`），无需任何转换。
- 🚀 **一条命令，无需编译。** `pip install gguflash` —— wheel 内已含预编译的 CUDA 引擎，cuBLAS 来自 NVIDIA 官方 wheel。
- 🖥️ **是服务端，不只是内核。** OpenAI 兼容 API、前缀缓存、图片输入、并发投机 lane、分页与 int8 KV 缓存。
- 💻 **跑在你手头已有的 GPU 上。** H100、H200、A100、A10、L4、L40S、RTX 30/40/50 系列以及 RTX PRO 6000，覆盖所有 `sm_80+` 的 NVIDIA GPU。

## 性能

![NVIDIA H100 单流解码吞吐对比](docs/assets/benchmark-decode.svg)

![NVIDIA H100 归一化解码加速比](docs/assets/benchmark-speedup.svg)

解码速度（token/s），**H100 发布基准**：MT-Bench / HumanEval / GSM8K 各取前 80 条提示，每条跑 3 次，生成 256 个新 token，贪心解码。
基线为 `llama.cpp`（`-fa on -ngl 99`；Qwen3.6/3.8 为 commit f5100a8，Muse 为 5c9cd37，Qwen4 与 Inkling-2-Mini 为 20dfac5）及其自带的 DFlash 2 投机解码，使用相同的草稿权重。

| 模型 | 数据集 | llama.cpp | llama.cpp + DFlash 2 | GGUFlash 普通 | GGUFlash 投机 | 相对 llama.cpp + DFlash 2 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B | MT-Bench | 87.9 | 230 | 110.9 | **500** | **2.17×** |
| | HumanEval | 87.8 | 250 | 110.4 | **551** | **2.20×** |
| | GSM8K | 86.2 | 296 | 110.9 | **603** | **2.04×** |
| Qwen3.6-35B-A3B | MT-Bench | 242.9 | 434 | 331.8 | **944** | **2.17×** |
| | HumanEval | 242.7 | 487 | 332.2 | **1,058** | **2.17×** |
| | GSM8K | 242.4 | 506 | 331.2 | **1,113** | **2.20×** |
| Muse-Glimmer-1.5-30B | MT-Bench | 91.2 | 282 | 129.8 | **631** | **2.24×** |
| | HumanEval | 92.2 | 400 | 129.6 | **909** | **2.27×** |
| | GSM8K | 92.6 | 431 | 130.0 | **878** | **2.04×** |
| Qwen4-35B-A3B | MT-Bench | 169.0 | 208 | 235.4 | **439** | **2.11×** |
| | HumanEval | 168.6 | 269 | 234.6 | **624** | **2.32×** |
| | GSM8K | 169.2 | 300 | 236.2 | **607** | **2.02×** |
| Inkling-2-Mini | MT-Bench | 128.9 | 198 | 182.0 | **449** | **2.27×** |
| | HumanEval | 128.7 | 230 | 181.3 | **537** | **2.34×** |
| | GSM8K | 127.6 | 235 | 183.4 | **543** | **2.31×** |

### 多卡 DeepSeek-V4.1-Flash（`8× H100` 与 `4× H100` —— OpenEvals Local LLM Leaderboard #1 / #3 / #4 / #6）

同机对比 `llama.cpp`（`525dba5`，CUDA 13.0 `sm_90a`，`-fa on -ngl 999 -sm layer`；DSpark 取其最优配置 `n_max=3, pmin=0.1`），统一 18 条 MT-Bench / HumanEval / GSM8K 精确相同 token ID 提示（`n=256`，贪心解码）。全部 5 组 GGUFlash 配置共 **90/90 对（23,040/23,040 token）** 普通解码与 DSpark 逐 token 100% 一致；`--ple-cpu` 可每卡节省 `25.6–31.5 GiB` 显存，延迟开销仅 `0.4–1.4%` 且与 `--ple-gpu` 逐位一致。

| 量化版本 | GPU 与 PLE 放置 | 显存 / 卡 | llama.cpp 普通 | llama.cpp + DSpark（最优） | GGUFlash 普通 | GGUFlash + DSpark | 相对 llama.cpp 普通 | 相对 llama.cpp + DSpark |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `UD-Q2_K_XL` (312 GiB) | 8× H100 (`--ple-gpu`) | 44.7 GiB | 67.0 *(tensor: 33.2)* | 107.4 *(n_max=5: 103.7)* | 109.6 | **306.3** *(峰值 406.4)* | **4.57×** | **2.85×** |
| `UD-Q2_K_XL` (312 GiB) | 4× H100 (`--ple-cpu`) | 54.2 GiB | 69.4 *(tensor: 47.9)* | 112.3 *(n_max=5: 108.5)* | 105.8 | **248.5** *(峰值 327.5)* | **3.58×** | **2.21×** |
| `UD-IQ2_XXS` (280 GiB) | 4× H100 (`--ple-cpu`) | 46.0 GiB | 71.6 | 113.4 *(n_max=5: 106.4)* | 103.9 | **233.5** *(峰值 322.1)* | **3.26×** | **2.06×** |
| `UD-IQ1_S` (217 GiB) | 4× H100 (`--ple-gpu` / `--ple-cpu`) | 65.4 / 39.8 GiB | 78.7 *(tensor: 49.7)* | 117.5 *(n_max=5: 112.2)* | 106.3 / 105.9 | **237.9 / 234.5** | **3.02× / 2.98×** | **2.03× / 2.00×** |
| `GSQ-RCO IQ2_XXS` (233 GiB) | 4× H100 (`--ple-cpu --ple`) | 41.1 GiB | 76.5 | 119.6 *(n_max=5: 112.6)* | 104.8 | **235.6** *(峰值 344.6)* | **3.08×** | **1.97×** |

预填充（H100，单条提示，取 3 次最好成绩；两个引擎读取完全相同的 token 序列）：

| 模型 | 945 | 2,699 | 5,999 | 10,999 | 29,999 |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 6.66 | 6.60 | 6.56 | 6.20 | 5.07 |
| Qwen3.6-35B-A3B | 18.2 | 26.2 | 25.9 | 25.5 | — |
| Muse-Glimmer-1.5-30B | 4.13 | 3.08 | 2.60 | 2.22 | 1.51 |
| Qwen4-35B-A3B | 14.3 | 12.8 | 7.87 | 6.68 | 5.29 |
| Inkling-2-Mini | 1.59 | 1.50 | 1.42 | 1.31 | 0.99 |

单位为千 token/s。另外也在 A100 和 RTX PRO 6000 上做了测量，输出同样逐字节一致：在 A100 上，投机模式下 GGUFlash 分别比
`llama.cpp` + DFlash 2 快 1.26–1.34 倍（27B）和 1.81–1.86 倍（35B-A3B）；在 RTX PRO 6000 上为
1.00–1.07 倍和 1.33–1.34 倍。置信区间、取值范围与完整测量协议见 [docs/performance.md](docs/performance.md)。

## 快速开始

```bash
pip install gguflash
gguflash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
```

首次运行会把 GGUF 下载到 Hugging Face 缓存，同时下载配套的 DFlash 2 草稿模型，并一次性转换到 `~/.cache/gguflash`，然后在
`http://127.0.0.1:8000` 提供服务。之后再启动会直接复用这两份文件，整个过程无需编译。

看到 `listening on http://127.0.0.1:8000` 后，在另一个终端里提问：

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
       "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]}'
```

任何兼容 OpenAI 的聊天界面或 SDK 都可以连接 `http://127.0.0.1:8000/v1`。在服务端终端按 Ctrl+C 即可停止。

### 环境要求

Linux x86_64，glibc 2.28 及以上（Ubuntu 20.04+、Debian 10+、RHEL / Rocky / Alma 8+）；Python 3.9+；计算能力 8.0 及以上的 NVIDIA GPU（A100、A10、RTX 30/40/50 系列、
L4、L40S、H100、H200、RTX PRO 6000）；驱动版本 ≥ 525。Blackwell GPU（驱动 ≥ 580）请安装 `pip install "gguflash[cu13]"` 以使用原生
sm_120 版本。`gguflash check` 会列出 GPU、驱动、选中的引擎版本以及 cuBLAS 的位置。

## 模型

GGUFlash 会自动为下列模型选择匹配的 DFlash 2 草稿模型。

| 模型 | GGUF | DFlash 2 草稿 | 视觉投影器 |
| --- | --- | --- | --- |
| Qwen3.8-27B | [`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2/tree/main) | [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) |
| Qwen3.6-35B-A3B | [`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [`incoai/Qwen3.6-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2/tree/main) | [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/main) | [`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/main) | [`mmproj-BF16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/main) | [`mmproj-BF16.gguf`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) |
| DeepSeek-V4.1-Flash (`TP=4`/`8`) | [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main) · [`ISTA-DASLab GSQ-RCO`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/main) | [`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf)（DSpark） | — |

用 `--model OWNER/REPO:VARIANT` 选择 GGUF 变体。模型家族是从 GGUF 文件头读出的，因此这些模型的其他量化版本同样可用
（见 [docs/models.md](docs/models.md)）。如需图片输入请加 `--mmproj`，并安装 `pip install "gguflash[vision]"`：

```bash
gguflash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M --mmproj unsloth/Qwen3.8-27B-GGUF:mmproj-F16
```

要离线使用本地文件，把 GGUFlash 指向一个 GGUF 文件和已导出的草稿模型即可：

```bash
python3 -m gguflash.install.export_draft --kind dflash2 /models/Qwen3.8-27B-DFlash2 /models/drafts/qwen3.8-27b   # 只需一次
gguflash serve --model /models/Qwen3.8-27B-UD-Q4_K_M.gguf --draft /models/drafts/qwen3.8-27b \
  --mmproj /models/mmproj-F16.gguf
```

多卡 `DeepSeek-V4.1-Flash`（使用 `make` 编译后直接运行）可在 `8× H100` 上使用 `--tp 8 --ple-gpu`，或在 `4× H100` 上使用 `--tp 4 --ple-cpu`（对于 `GSQ-RCO` 等独立 Engram GGUF 额外传入 `--ple <Engram.gguf>`）：

```bash
./gguflash -m DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf --df dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --tp 8 --ple-gpu --mode compare --list prompts.txt -n 256 --pmin 0.1
./gguflash -m DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf --ple DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --df dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf --tp 4 --ple-cpu --mode compare --list prompts.txt -n 256 --pmin 0.1
```

本地路径完全不会访问网络。草稿模型均从原作者仓库下载，本仓库不重新分发。

## 使用 API

支持 OpenAI Chat Completions 与 Completions，含流式输出、工具调用（增量式、`tool_choice`）、`reasoning_content`、停止串、随机种子、
带缓存 token 的用量统计，以及 `image_url` 图片输入（需 `--mmproj`）：

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen", "stream": true,
       "messages": [{"role": "user", "content": "Write a haiku about GPUs."}]}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
print(client.chat.completions.create(model="qwen", messages=[{"role": "user", "content": "Hello"}]).choices[0].message.content)
```

接口：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/completions`。字段说明见 [docs/api.md](docs/api.md)。

## 配置

`gguflash serve` 的主要选项（完整列表见 [docs/server.md](docs/server.md)；引擎参数与 `GGUFLASH_*` 开关见 [docs/flags.md](docs/flags.md)）：

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--model` | 必填 | GGUF 文件，或 `OWNER/REPO:VARIANT` 自动下载 |
| `--draft` | `auto` | 已导出的草稿前缀，或 `auto` 自动获取并导出匹配的草稿 |
| `--host`、`--port` | `127.0.0.1`、`8000` | 监听地址（请保持本机访问，或置于认证代理之后） |
| `--ctx` | `auto` | 上下文长度；`auto` 按空闲显存规划（上限 `--max-ctx`，32768） |
| `--cache-mb` | `6144` | 前缀缓存：多轮对话不必重新预填充 |
| `--gpu` | `0` | 每个 GPU 一个进程；可在负载均衡后端横向扩展 |
| `--lanes` | `0` | 并发请求一起解码并各自投机（`auto`：按模型上限） |
| `--mmproj` | 关 | 图片输入（27B、35B-A3B、Qwen4-35B-A3B、Muse-30B、Inkling-2-Mini） |
| `--engine-arg` | | 透传引擎参数，例如 `--engine-arg=--kv --engine-arg=q8`（int8 KV）、`--engine-arg=--kv-paged` |

其他命令：`gguflash run --model ... --prompt TEXT`（单条提示，普通与投机并排跑并做一致性校验）、`gguflash bench`（吞吐测试）、
`gguflash check`（环境报告，或配合 `--ids` / `--check` 做教师强制对比）。

## 设计

权重在加载时就被重排成 int8 张量核指令的寄存器布局；激活值由产生它的内核直接量化；所有归约都采用只与 K 有关的固定顺序，
因此同一行的结果与它旁边有多少行无关——单独解码时和作为 64 行验证中的一行时结果完全一致。草稿模型提出一整块 token，目标模型一次验证整块，
而循环层（Gated DeltaNet）会为每行保存状态磁带，并以相同的融合算术折回（fold）到已提交状态。这正是投机解码只改变速度的原因。
具体实现见 [docs/internals.md](docs/internals.md)。

## 新闻

- **2026-12** —— 全部单卡模型家族（`Qwen3.8-27B`、`Qwen3.6-35B-A3B`、`Muse-Glimmer-1.5-30B`、`Qwen4-35B-A3B`、`Inkling-2-Mini`、`Qwen3-8B`）投机解码与树验证内核全面升级：自适应树投机 + lookup DFlash 2 草稿、融合多行量化验证/草稿 GEMV、零拷贝 CUDA Graph 与融合循环/MoE/Loop 内核，推动全部 5 个 26B–35B 家族 15/15 单元全部突破 **`llama.cpp + DFlash 2` 的 2 倍**（**2.02–2.34×**），最高达 **1,113 tok/s**（`Qwen3.6-35B-A3B`）与 **`llama.cpp` 普通解码的 9.9 倍**（`Muse-Glimmer-1.5-30B`），贪心与多种子采样 100% 逐位无损。
- **2026-12** —— 新增多卡 `DeepSeek-V4.1-Flash`（`deepseek41`）支持（`TP=4`/`TP=8` NVLink P2P、40 层 384+1 MoE、4 流 mHC、MLA + KV 压缩 + Lightning Indexer、L1/L14 Engram PLE 与零拷贝固定主机内存模式 `--ple-cpu` 及独立 `--ple` 叠加、统一 16 格式 INT8 张量核 `QMat` 覆盖 `UD-Q2_K_XL` / `UD-IQ2_XXS` / `UD-IQ1_S` / `GSQ-RCO IQ2_XXS`，以及全图 CUDA Graph + DSpark 5-token 投机解码）：`8× H100` 最高 **306.3 tok/s**（`llama.cpp` 普通解码的 **4.57 倍**、`llama.cpp + DSpark` 的 **2.85 倍**），`4× H100` 达 **233.5–248.5 tok/s**（`llama.cpp` 普通解码的 **2.98–3.58 倍**、`llama.cpp + DSpark` 的 **1.97–2.21 倍**），`90/90` 逐位一致。
- **2026-12** —— 新增 `Inkling-2-Mini`（`inkling2_loop`）全功能支持（24 层→48 次循环访问 MoE、5:1 SWA-1024 / 全局相对位置注意力、4 抽头短卷积、128 个 SiTU 专家、rank-64 循环消息控制器、6 次访问分块注意力残差、DFlash 2 + 稀疏 `top_k=16` 选择器 + 自适应置信截断、视觉编码塔、并发 lanes、分页与 int8 KV 缓存；仅需 18.2 GiB 显存）：H100 单流解码最高 408 tok/s，达 `llama.cpp` + DFlash 2 的 1.77 倍。
- **2026-12** —— 新增 `Qwen4-35B-A3B`（`qwen4exp`）全功能支持（20.5B 参数逐层嵌入 PLE + `<48 GiB` GPU 自动零拷贝主机映射、4 流 DSV4 超连接、30 层 GDN + 10 层 QSA 稀疏注意力、256 专家 MoE、DFlash 2 + 候选选择器、视觉编码塔、并发 lanes、分页与 int8 KV 缓存）：H100 单流解码最高 567 tok/s，达 `llama.cpp` + DFlash 2 的 2.11 倍。
- **2026-12** —— 新增 `Muse-Glimmer-1.5-30B` 全功能支持（DFlash 2 + 候选选择器投机解码、滑动窗口 + 全局注意力、视觉编码塔、并发 lanes、分页与 int8 KV 缓存）：H100 单流解码最高 710 tok/s，达 `llama.cpp` 普通解码的 7.7 倍。
- **2026-12** —— GGUFlash 0.1.1：`gguflash bench` / `gguflash check` 会原样把 `--mode` 等引擎参数传给引擎。
- **2026-12** —— GGUFlash 0.1.0 发布：DFlash 2 投机解码、分页与 int8 KV 缓存、图片输入，以及 OpenAI 兼容服务端。
  版本说明：[docs/release-notes/0.1.0.md](docs/release-notes/0.1.0.md)。

## 引用

如果 GGUFlash 对你的研究有帮助，请引用这篇系统演示论文：

```bibtex
@inproceedings{gguflash2027,
  title     = {{GGUFlash}: Lossless Speculative Decoding for Quantized {GGUF} Models on {CUDA}},
  author    = {{The GGUFlash authors}},
  booktitle = {Proceedings of the 32nd International Conference on Computational Linguistics (COLING 2027), System Demonstrations},
  year      = {2027},
  url       = {https://github.com/chi2liu/gguflash}
}
```

## 参考

GGUFlash 建立在公开发布的工作之上——包括它使用的草稿权重，以及它所沿袭的设计：

- **Splash** —— 本项目的设计来源，Apple 芯片上的本地推理引擎。 <https://github.com/incoai/splash>
- **DFlash** —— 块扩散投机解码方法：<https://github.com/z-lab/dflash>
- **DFlash 2**（Qwen3.8-27B、Qwen3.6-35B-A3B、Qwen4-35B-A3B、Muse-Glimmer-1.5-30B 与 Inkling-2-Mini 草稿）—— [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) · [`incoai/Qwen3.6-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2) · [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) · [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) · [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
- **DSpark**（DeepSeek-V4.1-Flash 草稿）—— [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf)
- **模型** —— [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) · [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) · [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) · [Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · [DeepSeek-V4.1-Flash (Unsloth)](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) · [DeepSeek-V4.1-Flash (GSQ-RCO)](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
- **基线** —— `llama.cpp`（commit f5100a8），MIT：<https://github.com/ggml-org/llama.cpp>

## 参与贡献

欢迎贡献。[CONTRIBUTING.md](CONTRIBUTING.md) 介绍了构建方式、回归测试门禁，以及一个 pull request 应包含哪些内容。安全问题请见
[SECURITY.md](SECURITY.md)。

- [文档](docs/README.md)：模型、服务端、API、引擎参数、内部实现、验证与性能。
- [从源码构建与打包](docs/package.md)：`make`、发布 wheel、部署。
- 问题反馈：`https://github.com/chi2liu/gguflash/issues`

## 许可证

Apache License 2.0 —— 见 [LICENSE](LICENSE)。Copyright 2026 The GGUFlash authors.

GGUFlash 使用了 `llama.cpp`（MIT）的 ggml 查找表和 GGUF 布局，其 wheel 内附带一个仅用 CPU 的 `llama.cpp` `llama-server` 作为分词器。
模型权重与草稿权重均从原作者仓库下载，遵循各自的许可证。详见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)。
