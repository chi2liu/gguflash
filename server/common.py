# GGUFlash server — part of the OpenAI-compatible HTTP front end (standard library only).
import sys, time

# end-of-turn token ids per model family (family keys follow the engine: 8 = qwen3, 27 = qwen35, 36 = qwen35moe, muse = muse-glimmer, qwen4 = qwen4exp, inkling = inkling2_loop)
STOPS = {"8": [151645, 151643], "27": [248046, 248044], "36": [248046, 248044], "muse": [200008, 200001], "qwen4": [248046, 248044], "inkling": [200006, 199999]}

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)
