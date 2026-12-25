# GGUFlash install — which DFlash draft belongs to which target model.
"""Target model -> draft checkpoint table (the draft checkpoints are third-party; see THIRD_PARTY_NOTICES)."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Family:
    key: str            # server / test key
    arch: str           # GGUF general.architecture
    hidden: int         # embedding_length, to tell sizes of one architecture apart
    name: str           # human readable target
    draft_repo: str     # Hugging Face repo of the matching draft
    draft_kind: str     # exporter flavour: 'dflash' (v1) or 'dflash2'
    draft_license: str
    default_target: str # suggested GGUF repo:variant

FAMILIES = [
    Family("8",    "qwen3",        4096, "Qwen3-8B",            "z-lab/Qwen3-8B-DFlash-b16",                "dflash",  "MIT",        "unsloth/Qwen3-8B-GGUF:Q4_K_M"),
    Family("27",   "qwen35",       5120, "Qwen3.8-27B",         "incoai/Qwen3.8-27B-DFlash2",               "dflash2", "Apache-2.0", "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M"),
    Family("36",   "qwen35moe",    2048, "Qwen3.6-35B-A3B",     "incoai/Qwen3.6-35B-A3B-DFlash2",           "dflash2", "Apache-2.0", "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M"),
    Family("muse", "muse-glimmer", 6656, "Muse-Glimmer-1.5-30B", "meta-models/Muse-Glimmer-1.5-30B-assistant", "dflash2", "Apache-2.0", "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K"),
    Family("qwen4",  "qwen4exp",      2048, "Qwen4-35B-A3B",        "incoai/Qwen4-35B-A3B-DFlash2",               "dflash2", "Apache-2.0", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"),
    Family("inkling","inkling2_loop", 2304, "Inkling-2-Mini",       "incoai/Inkling-2-Mini-DFlash2",              "dflash2", "Apache-2.0", "unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M"),
]

def lookup(arch, hidden):
    for f in FAMILIES:
        if f.arch == arch and f.hidden == hidden: return f
    return None
