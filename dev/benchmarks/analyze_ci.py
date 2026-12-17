# Per-prompt statistics for the paper benchmark: each prompt's tok/s is the mean of its 3 runs; 95% bootstrap CIs resample the 80 prompts.
import re, os, random, statistics as st, sys
random.seed(1)
H = os.environ.get("GF_BENCH_OUT") or os.path.join(os.environ["GF_DATA"], "bench_data")
def runs(path):
    v = []
    for l in open(path):
        m = re.search(r"DFlash2 spec: \d+ tok in [\d.]+s = ([\d.]+) tok/s\s+tokens/cycle=([\d.]+)", l) or re.search(r"decode \d+ tok in [\d.]+s = ([\d.]+) tok/s(?:\s+tokens/cycle=([\d.]+))?", l)
        if m: v.append((float(m.group(1)), float(m.group(2)) if m.group(2) else None))
    return v
def per_prompt(v, key=0):
    n = len(v) // 3; return [st.mean(v[i + 80 * r][key] for r in range(3)) for i in range(80)] if n == 80 else None
def boot(xs, f, B=10000):
    r = sorted(f([xs[random.randrange(len(xs))] for _ in xs]) for _ in range(B)); return r[int(.025 * B)], r[int(.975 * B)]
for model, d in (("8B", "out8"), ("27B", "out"), ("35B-A3B", "out36")):
    for s, nm in (("mt", "MT-Bench"), ("he", "HumanEval"), ("gsm", "GSM8K")):
        if not os.path.exists(f"{H}/{d}/df_{s}.log"): continue
        pv = runs(f"{H}/{d}/plain_{s}.log"); dv = runs(f"{H}/{d}/df_{s}.log")
        P = per_prompt(pv); S = per_prompt(dv); T = per_prompt(dv, 1)
        sp = [b / a for a, b in zip(P, S)]
        mlo, mhi = boot(S, st.mean); slo, shi = boot(sp, st.mean)
        print(f"{model} & {nm} & {st.mean(P):.1f} & {st.mean(S):.0f} [{mlo:.0f}, {mhi:.0f}] & {st.median(S):.0f} & {st.mean(sp):.2f} [{slo:.2f}, {shi:.2f}] & {st.median(sp):.2f} & {sum(1 for x in sp if x < 1.5)}/80 & {min(T):.1f}--{max(T):.1f} \\\\")
