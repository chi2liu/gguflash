# Summarize paper benchmark logs: per-dataset mean/std tok/s (plain vs DFlash2), speedup, tokens/cycle, and byte-identity of outputs
import re, sys, os, glob, statistics as st
D = os.path.join(os.environ["GF_DATA"], "bench_data", os.environ.get("OUTDIR", "out"))
for s in (sys.argv[1:] or ["mt", "he", "gsm"]):
    res = {}
    for k in ["plain", "df"]:
        v = []; tpc = []
        for l in open(f"{D}/{k}_{s}.log"):
            m = re.search(r"DFlash2 spec: \d+ tok in [\d.]+s = ([\d.]+) tok/s\s+tokens/cycle=([\d.]+)", l) or re.search(r"decode \d+ tok in [\d.]+s = ([\d.]+) tok/s(?:\s+tokens/cycle=([\d.]+))?", l)
            if m: v.append(float(m.group(1)))
            if m and m.group(2): tpc.append(float(m.group(2)))
        res[k] = (v, tpc)
    n = len(res["plain"][0]); same = tot = 0
    for f in glob.glob(f"{D}/plain_{s}.*"):
        i = f.rsplit(".", 1)[1]
        if not i.isdigit(): continue
        g = f"{D}/df_{s}.{i}"
        if os.path.exists(g): tot += 1; same += open(f).read().split() == open(g).read().split()
    pv, dv = res["plain"][0], res["df"][0]
    sp = [b / a for a, b in zip(pv, dv)] if len(pv) == len(dv) else []
    print(f"{s}: runs plain={len(pv)} df={len(dv)}  plain {st.mean(pv):.1f}±{st.pstdev(pv):.1f}  dflash2 {st.mean(dv):.1f}±{st.pstdev(dv):.1f} tok/s  "
          f"speedup mean {st.mean(sp) if sp else 0:.2f}x (min {min(sp) if sp else 0:.2f}, max {max(sp) if sp else 0:.2f})  tok/cycle {st.mean(res['df'][1]) if res['df'][1] else 0:.2f}  identical {same}/{tot}")
