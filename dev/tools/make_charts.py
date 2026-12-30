#!/usr/bin/env python3
"""Generate vector SVG benchmark charts in docs/assets/ (standard library only, deterministic output)."""
import html, os

FONT = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif"

def esc(s):
    return html.escape(str(s), quote=True)

def emit_decode_chart(path):
    W, H = 1200, 1054
    models = [
        {
            "name": "Qwen3.8-27B",
            "meta": "GDN + Full Attn 64L · UD-Q4_K_M · DFlash 2",
            "badge": "Up to 7.0× llama.cpp",
            "ymax": 740,
            "ticks": [0, 200, 400, 600],
            "rows": [
                ("MT-Bench",  87.9, 230, 110.9, 500.2, "2.17×"),
                ("HumanEval", 87.8, 250, 110.4, 550.5, "2.20×"),
                ("GSM8K",     86.2, 296, 110.9, 602.5, "2.04×"),
            ],
        },
        {
            "name": "Qwen3.6-35B-A3B",
            "meta": "GDN + 256-Expert MoE 40L · UD-Q4_K_M · DFlash 2",
            "badge": "Up to 4.6× llama.cpp",
            "ymax": 1360,
            "ticks": [0, 400, 800, 1200],
            "rows": [
                ("MT-Bench",  242.9, 434, 331.8, 943.7, "2.17×"),
                ("HumanEval", 242.7, 487, 332.2, 1057.9, "2.17×"),
                ("GSM8K",     242.4, 506, 331.2, 1113.0, "2.20×"),
            ],
        },
        {
            "name": "Muse-Glimmer-1.5-30B",
            "meta": "SWA + Full Attn 52L · INT4-Q4_K · DFlash 2",
            "badge": "Up to 9.9× llama.cpp",
            "ymax": 1120,
            "ticks": [0, 300, 600, 900],
            "rows": [
                ("MT-Bench",  91.2, 282, 129.8, 630.5, "2.24×"),
                ("HumanEval", 92.2, 400, 129.6, 909.2, "2.27×"),
                ("GSM8K",     92.6, 431, 130.0, 878.1, "2.04×"),
            ],
        },
        {
            "name": "Qwen4-35B-A3B",
            "meta": "PLE + DSV4 HC + GDN/QSA + 256-Exp MoE 40L · UD-Q4_K_M · DFlash 2",
            "badge": "Up to 3.7× llama.cpp",
            "ymax": 760,
            "ticks": [0, 200, 400, 600],
            "rows": [
                ("MT-Bench",  169.0, 208.2, 235.4, 439.3, "2.11×"),
                ("HumanEval", 168.6, 269.3, 234.6, 623.6, "2.32×"),
                ("GSM8K",     169.2, 300.2, 236.2, 607.3, "2.02×"),
            ],
        },
        {
            "name": "Inkling-2-Mini",
            "meta": "24L→48V Loop + RelPos/Conv + 128-Exp MoE · UD-Q4_K_M · DFlash 2",
            "badge": "Up to 4.3× llama.cpp",
            "ymax": 660,
            "ticks": [0, 200, 400, 600],
            "rows": [
                ("MT-Bench",  128.9, 197.6, 182.0, 448.8, "2.27×"),
                ("HumanEval", 128.7, 230.2, 181.3, 537.4, "2.34×"),
                ("GSM8K",     127.6, 235.1, 183.4, 542.6, "2.31×"),
            ],
        },
    ]

    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="Single-stream decode throughput on NVIDIA H100 across five GGUF model families">',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="16" fill="#ffffff" stroke="#dbe3ee" stroke-width="1.5"/>',
        f'<rect x="28" y="20" width="26" height="4" rx="2" fill="#06b6d4"/><rect x="53" y="20" width="26" height="4" rx="0" fill="#2563eb"/><rect x="78" y="20" width="26" height="4" rx="2" fill="#7c3aed"/>',
        f'<text x="28" y="45" font-family="{FONT}" font-size="19.5" font-weight="700" fill="#0f172a">'
        f'Single-Stream Decode Throughput on NVIDIA H100 (tokens/s)</text>',
        f'<text x="28" y="65" font-family="{FONT}" font-size="12.2" fill="#475569">'
        f'80 prompts × 3 runs per dataset · 256 new tokens · greedy · 100% byte-identical output between plain and speculative</text>',
    ]

    leg = [
        ("llama.cpp (autoregressive)", "#cbd5e1", 254),
        ("llama.cpp + DFlash 2 (same draft)", "#64748b", 304),
        ("GGUFlash plain (custom kernels)", "#38bdf8", 274),
        ("GGUFlash speculative", "#2563eb", 220),
    ]
    p.append(f'<rect x="28" y="77" width="{W-56}" height="32" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    cx = 44
    for label, fill, step in leg:
        p.append(f'<rect x="{cx}" y="87" width="12" height="12" rx="3" fill="{fill}"/>')
        p.append(f'<text x="{cx+18}" y="97.5" font-family="{FONT}" font-size="11.2" font-weight="600" fill="#334155">{esc(label)}</text>')
        cx += step

    pw, ph = 558, 286
    positions = [(28, 122), (614, 122), (28, 424), (614, 424), (28, 726)]
    colors = ["#cbd5e1", "#64748b", "#38bdf8", "#2563eb"]

    for m, (px, py) in zip(models, positions):
        p.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
        p.append(f'<text x="{px+18}" y="{py+27}" font-family="{FONT}" font-size="15" font-weight="700" fill="#0f172a">{esc(m["name"])}</text>')
        p.append(f'<text x="{px+18}" y="{py+44}" font-family="{FONT}" font-size="10.2" fill="#64748b">{esc(m["meta"])}</text>')
        bw = 154
        bx = px + pw - bw - 16
        p.append(f'<rect x="{bx}" y="{py+14}" width="{bw}" height="24" rx="12" fill="#ecfeff" stroke="#a5f3fc" stroke-width="1"/>')
        p.append(f'<text x="{bx+bw/2}" y="{py+30}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="#0e7490">{esc(m["badge"])}</text>')

        gx0, gx1 = px + 56, px + pw - 18
        gy0, gy1 = py + 76, py + ph - 34
        gh = gy1 - gy0
        ymax = m["ymax"]

        for tk in m["ticks"]:
            yy = gy1 - (tk / ymax) * gh
            dash = "" if tk == 0 else ' stroke-dasharray="3,3"'
            stroke = "#cbd5e1" if tk == 0 else "#e2e8f0"
            p.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
            p.append(f'<text x="{gx0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="#64748b">{tk:,}</text>')

        gw = (gx1 - gx0) / 3.0
        bar_w = 29
        gap = 5
        cluster_w = 4 * bar_w + 3 * gap

        for r_i, (ds, v_ll, v_lldf, v_gfp, v_gfs, sp_badge) in enumerate(m["rows"]):
            gcx = gx0 + (r_i + 0.5) * gw
            bx0 = gcx - cluster_w / 2.0
            vals = [v_ll, v_lldf, v_gfp, v_gfs]
            for b_i, (val, col) in enumerate(zip(vals, colors)):
                bh = max(2.0, (val / ymax) * gh)
                x = bx0 + b_i * (bar_w + gap)
                y = gy1 - bh
                p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{col}"/>')
                lbl = f"{int(val + 0.5):,}"
                is_hero = (b_i == 3)
                fw = "700" if is_hero else "500"
                fc = "#1d4ed8" if is_hero else "#475569"
                fs = "10.5" if is_hero else "9.8"
                p.append(f'<text x="{x + bar_w/2:.1f}" y="{y - 5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="{fs}" font-weight="{fw}" fill="{fc}">{lbl}</text>')
                if is_hero:
                    pw_b, ph_b = 44, 17
                    pbx = x + bar_w / 2 - pw_b / 2
                    pby = y - 36
                    p.append(f'<rect x="{pbx:.1f}" y="{pby:.1f}" width="{pw_b}" height="{ph_b}" rx="8.5" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>')
                    p.append(f'<text x="{x + bar_w/2:.1f}" y="{pby + 12:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="700" fill="#1d4ed8">{esc(sp_badge)}</text>')

            p.append(f'<text x="{gcx:.1f}" y="{gy1 + 19}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">{esc(ds)}</text>')

    # Panel 6: Architectural & Release Summary Card
    sx, sy = 614, 726
    p.append(f'<rect x="{sx}" y="{sy}" width="{pw}" height="{ph}" rx="12" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>')
    p.append(f'<text x="{sx+22}" y="{sy+30}" font-family="{FONT}" font-size="15" font-weight="700" fill="#f8fafc">Release Summary Across 5 Model Families</text>')
    p.append(f'<text x="{sx+22}" y="{sy+48}" font-family="{FONT}" font-size="11" fill="#94a3b8">Why custom verify/fold kernels outperform generic graph execution</text>')
    cards = [
        (sx + 22,  sy + 64,  250, 98, "#38bdf8", "2.6–9.9×",      "vs. llama.cpp Plain",       "439–1,113 tok/s across 26B–35B", "hybrid, MoE & looped GGUF models"),
        (sx + 286, sy + 64,  250, 98, "#22d3ee", "2.02–2.34×",    "vs. llama.cpp + DFlash 2",  "Same draft checkpoints;",        ">2× on all 15/15 benchmark cells"),
        (sx + 22,  sy + 172, 250, 98, "#a78bfa", "1.26–1.44×",    "Plain Kernel Advantage",    "Planar int8 TC GEMV + fused",    "GDN, QSA, PLE, HC & Loop ops"),
        (sx + 286, sy + 172, 250, 98, "#34d399", "3,600 / 3,600", "Bitwise-Lossless Output",   "Every greedy & sampled run",     "matches plain token-for-token"),
    ]
    for cx0, cy0, cw0, ch0, acc, big, ttl, d1, d2 in cards:
        p.append(f'<rect x="{cx0}" y="{cy0}" width="{cw0}" height="{ch0}" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1"/>')
        p.append(f'<text x="{cx0+14}" y="{cy0+28}" font-family="{FONT}" font-size="19.5" font-weight="700" fill="{acc}">{esc(big)}</text>')
        p.append(f'<text x="{cx0+14}" y="{cy0+47}" font-family="{FONT}" font-size="11.2" font-weight="700" fill="#e2e8f0">{esc(ttl)}</text>')
        p.append(f'<text x="{cx0+14}" y="{cy0+66}" font-family="{FONT}" font-size="9.8" fill="#94a3b8">{esc(d1)}</text>')
        p.append(f'<text x="{cx0+14}" y="{cy0+81}" font-family="{FONT}" font-size="9.8" fill="#94a3b8">{esc(d2)}</text>')

    p.append(f'<text x="28" y="{H-15}" font-family="{FONT}" font-size="11" fill="#64748b">'
             f'Blue pill badges above GGUFlash speculative bars show speedup over llama.cpp + DFlash 2 running the identical draft checkpoint · Higher is better</text>')
    p.append("</svg>")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", encoding="utf-8").write("\n".join(p) + "\n")
    return path


def emit_speedup_chart(path):
    W, H = 1200, 524
    left_rows = [
        ("Muse-Glimmer-1.5-30B", "INT4-Q4_K",  [6.91, 9.86, 9.48]),
        ("Qwen3.8-27B",          "UD-Q4_K_M",  [5.69, 6.27, 6.99]),
        ("Qwen3.6-35B-A3B",      "UD-Q4_K_M",  [3.89, 4.36, 4.59]),
        ("Inkling-2-Mini",       "UD-Q4_K_M",  [3.48, 4.18, 4.25]),
        ("Qwen4-35B-A3B",        "UD-Q4_K_M",  [2.60, 3.70, 3.59]),
    ]
    right_rows = [
        ("Inkling-2-Mini",       "DFlash 2",   [2.27, 2.34, 2.31]),
        ("Muse-Glimmer-1.5-30B", "DFlash 2",   [2.24, 2.27, 2.04]),
        ("Qwen4-35B-A3B",        "DFlash 2",   [2.11, 2.32, 2.02]),
        ("Qwen3.6-35B-A3B",      "DFlash 2",   [2.17, 2.17, 2.20]),
        ("Qwen3.8-27B",          "DFlash 2",   [2.17, 2.20, 2.04]),
    ]
    ds_colors = [
        ("MT-Bench",  "#38bdf8"),
        ("HumanEval", "#2563eb"),
        ("GSM8K",     "#7c3aed"),
    ]

    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="Normalized decode speedup of GGUFlash over llama.cpp plain and llama.cpp + DFlash 2">',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="16" fill="#ffffff" stroke="#dbe3ee" stroke-width="1.5"/>',
        f'<rect x="28" y="20" width="26" height="4" rx="2" fill="#06b6d4"/><rect x="53" y="20" width="26" height="4" rx="0" fill="#2563eb"/><rect x="78" y="20" width="26" height="4" rx="2" fill="#7c3aed"/>',
        f'<text x="28" y="45" font-family="{FONT}" font-size="19" font-weight="700" fill="#0f172a">'
        f'Normalized Speedup on NVIDIA H100 — Total Gain &amp; Same-Draft Engine Gain</text>',
        f'<text x="28" y="66" font-family="{FONT}" font-size="12" fill="#475569">'
        f'Left: end-to-end speedup over llama.cpp autoregressive · Right: kernel &amp; verify/fold speedup over llama.cpp + DFlash 2 with the same draft</text>',
    ]

    lx = 842
    p.append(f'<rect x="{lx-14}" y="22" width="330" height="32" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    cx = lx
    for name, col in ds_colors:
        p.append(f'<rect x="{cx}" y="32" width="12" height="12" rx="3" fill="{col}"/>')
        p.append(f'<text x="{cx+18}" y="42.5" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">{esc(name)}</text>')
        cx += 108

    panels = [
        (28,  86, 558, 400, "Speedup vs. llama.cpp Plain (Autoregressive)", "1.0× = llama.cpp (-fa on -ngl 99)", left_rows,  11.4, [0, 1, 2, 4, 6, 8, 10]),
        (614, 86, 558, 400, "Speedup vs. llama.cpp + DFlash 2 (Same Draft)", "1.0× = llama.cpp + DFlash 2", right_rows, 2.75, [0, 0.5, 1.0, 1.5, 2.0, 2.5]),
    ]

    for px, py, pw, ph, title, sub, rows, xmax, ticks in panels:
        p.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
        p.append(f'<text x="{px+18}" y="{py+26}" font-family="{FONT}" font-size="14.2" font-weight="700" fill="#0f172a">{esc(title)}</text>')
        p.append(f'<text x="{px+18}" y="{py+43}" font-family="{FONT}" font-size="11" fill="#64748b">{esc(sub)}</text>')

        gx0, gx1 = px + 188, px + pw - 38
        gy0, gy1 = py + 58, py + ph - 32
        gw = gx1 - gx0
        gh = gy1 - gy0

        for tk in ticks:
            xx = gx0 + (tk / xmax) * gw
            is_base = abs(tk - 1.0) < 1e-6
            stroke = "#ef4444" if is_base else ("#cbd5e1" if tk == 0 else "#e2e8f0")
            sw = "1.5" if is_base else "1"
            dash = ' stroke-dasharray="4,3"' if is_base else ("" if tk == 0 else ' stroke-dasharray="3,3"')
            p.append(f'<line x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy1}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
            lbl = f"{tk:g}×"
            fc = "#dc2626" if is_base else "#64748b"
            fw = "700" if is_base else "500"
            p.append(f'<text x="{xx:.1f}" y="{gy1+17}" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="{fw}" fill="{fc}">{lbl}</text>')

        row_h = gh / len(rows)
        bar_h = 12.5
        gap = 3
        cluster_h = 3 * bar_h + 2 * gap

        for r_i, (mname, msub, vals) in enumerate(rows):
            rcy = gy0 + (r_i + 0.5) * row_h
            p.append(f'<text x="{gx0-10}" y="{rcy-2:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.8" font-weight="700" fill="#0f172a">{esc(mname)}</text>')
            p.append(f'<text x="{gx0-10}" y="{rcy+13:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#64748b">{esc(msub)}</text>')
            by0 = rcy - cluster_h / 2.0
            for b_i, (val, (_, col)) in enumerate(zip(vals, ds_colors)):
                bw = max(2.0, (val / xmax) * gw)
                by = by0 + b_i * (bar_h + gap)
                p.append(f'<rect x="{gx0}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="3.5" fill="{col}"/>')
                p.append(f'<text x="{gx0 + bw + 6:.1f}" y="{by + 10:.1f}" font-family="{FONT}" font-size="10.2" font-weight="700" fill="#1e293b">{val:.2f}×</text>')

    p.append(f'<text x="28" y="{H-14}" font-family="{FONT}" font-size="11" fill="#64748b">'
             f'Red dashed line marks 1.0× baseline · Plain autoregressive GGUFlash alone is already 1.26–1.44× faster than llama.cpp before speculation</text>')
    p.append("</svg>")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", encoding="utf-8").write("\n".join(p) + "\n")
    return path


def emit_scaling_chart(path):
    W, H = 1200, 524
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-label="Concurrent speculative lanes scaling and GPU memory footprint on H100">',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="16" fill="#ffffff" stroke="#dbe3ee" stroke-width="1.5"/>',
        f'<rect x="28" y="20" width="26" height="4" rx="2" fill="#06b6d4"/><rect x="53" y="20" width="26" height="4" rx="0" fill="#2563eb"/><rect x="78" y="20" width="26" height="4" rx="2" fill="#7c3aed"/>',
        f'<text x="28" y="45" font-family="{FONT}" font-size="19.5" font-weight="700" fill="#0f172a">'
        f'Concurrent Speculative Serving (--lanes) &amp; GPU Memory Footprint</text>',
        f'<text x="28" y="66" font-family="{FONT}" font-size="12.2" fill="#475569">'
        f'Left: aggregate lossless speculative throughput across concurrent lanes (60 mixed prompts) · Right: peak VRAM at --ctx 2048</text>',
    ]

    px, py, pw, ph = 28, 86, 576, 400
    p.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    p.append(f'<text x="{px+18}" y="{py+26}" font-family="{FONT}" font-size="14.2" font-weight="700" fill="#0f172a">Aggregate Throughput vs. Concurrent Lanes (--lanes 1..8)</text>')
    p.append(f'<text x="{px+18}" y="{py+43}" font-family="{FONT}" font-size="11" fill="#64748b">Every lane verifies speculatively in one shared pass with byte-identical output</text>')

    gx0, gx1 = px + 58, px + pw - 152
    gy0, gy1 = py + 64, py + ph - 38
    gw, gh = gx1 - gx0, gy1 - gy0
    ymax = 1120

    for tk in [0, 250, 500, 750, 1000]:
        yy = gy1 - (tk / ymax) * gh
        dash = "" if tk == 0 else ' stroke-dasharray="3,3"'
        stroke = "#cbd5e1" if tk == 0 else "#e2e8f0"
        p.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        p.append(f'<text x="{gx0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="#64748b">{tk:,}</text>')

    xs_lbl = ["1 lane", "2 lanes", "4 lanes", "8 lanes"]
    for i, lbl in enumerate(xs_lbl):
        xx = gx0 + (i / 3.0) * gw
        p.append(f'<line x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy1}" stroke="#eef2f7" stroke-width="1"/>')
        p.append(f'<text x="{xx:.1f}" y="{gy1+19}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="#334155">{lbl}</text>')

    # Per-point (dx, dy) offsets and end_dy tuned so all 5 trajectories stay cleanly separated
    series = [
        ("Qwen4-35B-A3B",   "#ea580c", [437, 647, 805,  986],  [(22, 4),   (16, 15),  (-14, -10), (0, -10)],  -5),
        ("Qwen3.6-35B-A3B", "#2563eb", [701, 816, 892,  974],  [(16, -11), (0, -9),   (0, -9),    (-14, 17)], 11),
        ("Muse-1.5-30B",    "#7c3aed", [494, 679, 792,  864],  [(16, -11), (-14, -9), (14, 16),   (0, 16)],   5),
        ("Inkling-2-Mini",  "#db2777", [319, 436, 542,  676],  [(20, -10), (0, -10),  (0, -10),   (0, -9)],   4),
        ("Qwen3.8-27B",     "#0d9488", [315, 432, 519,  567],  [(14, 16),  (0, 16),   (0, 16),    (0, 16)],   4),
    ]
    for name, col, vals, offsets, end_dy in series:
        pts = [(gx0 + (i / 3.0) * gw, gy1 - (v / ymax) * gh) for i, v in enumerate(vals)]
        d_str = " ".join(("M" if i == 0 else "L") + f"{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        p.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>')
        for (x, y), v, (dx, dy) in zip(pts, vals, offsets):
            p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#ffffff" stroke="{col}" stroke-width="2.4"/>')
            p.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="700" fill="{col}">{v:,}</text>')
        lx_end, ly_end = pts[-1]
        p.append(f'<text x="{lx_end+12:.1f}" y="{ly_end+end_dy:.1f}" font-family="{FONT}" font-size="10.8" font-weight="700" fill="{col}">{esc(name)}</text>')

    rx, ry, rw, rh = 620, 86, 552, 400
    p.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    p.append(f'<text x="{rx+18}" y="{ry+26}" font-family="{FONT}" font-size="14.2" font-weight="700" fill="#0f172a">Peak GPU Memory at --ctx 2048 (GiB)</text>')
    p.append(f'<text x="{rx+18}" y="{ry+43}" font-family="{FONT}" font-size="10.8" fill="#64748b">3 of 5 families fit in 24 GiB · Qwen4 auto-maps 10.7 GiB PLE to 28.9 GiB on &lt;48 GiB GPUs</text>')

    p.append(f'<rect x="{rx+rw-204}" y="{ry+10}" width="74" height="22" rx="6" fill="#ffffff" stroke="#e2e8f0"/>')
    p.append(f'<rect x="{rx+rw-196}" y="{ry+16}" width="10" height="10" rx="2.5" fill="#38bdf8"/>')
    p.append(f'<text x="{rx+rw-181}" y="{ry+25}" font-family="{FONT}" font-size="10.2" font-weight="600" fill="#334155">Plain</text>')
    p.append(f'<rect x="{rx+rw-122}" y="{ry+10}" width="106" height="22" rx="6" fill="#ffffff" stroke="#e2e8f0"/>')
    p.append(f'<rect x="{rx+rw-114}" y="{ry+16}" width="10" height="10" rx="2.5" fill="#2563eb"/>')
    p.append(f'<text x="{rx+rw-99}" y="{ry+25}" font-family="{FONT}" font-size="10.2" font-weight="600" fill="#334155">Speculative</text>')

    mx0, mx1 = rx + 184, rx + rw - 52
    my0, my1 = ry + 64, ry + rh - 36
    mw, mh = mx1 - mx0, my1 - my0
    mmax = 44.0

    for tk in [0, 12, 24, 32, 42]:
        xx = mx0 + (tk / mmax) * mw
        is_24 = (tk == 24)
        stroke = "#f59e0b" if is_24 else ("#cbd5e1" if tk == 0 else "#e2e8f0")
        sw = "1.5" if is_24 else "1"
        dash = ' stroke-dasharray="4,3"' if is_24 else ("" if tk == 0 else ' stroke-dasharray="3,3"')
        p.append(f'<line x1="{xx:.1f}" y1="{my0}" x2="{xx:.1f}" y2="{my1}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        lbl = f"{tk} GiB"
        fc = "#b45309" if is_24 else "#64748b"
        fw = "700" if is_24 else "500"
        p.append(f'<text x="{xx:.1f}" y="{my1+18}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="{fw}" fill="{fc}">{lbl}</text>')

    mem_rows = [
        ("Inkling-2-Mini",       "449–543 tok/s",     17.5, 18.2),
        ("Muse-Glimmer-1.5-30B", "631–909 tok/s",     17.7, 23.0),
        ("Qwen3.6-35B-A3B",      "944–1,113 tok/s",   22.0, 22.8),
        ("Qwen3.8-27B",          "500–603 tok/s",     21.9, 25.3),
        ("Qwen4-35B-A3B*",       "439–624 tok/s",     28.4, 28.9),
    ]
    row_h = mh / len(mem_rows)
    bh = 13
    gap = 3
    for i, (mname, mspd, vp, vs) in enumerate(mem_rows):
        rcy = my0 + (i + 0.5) * row_h
        p.append(f'<text x="{mx0-10}" y="{rcy-2:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.6" font-weight="700" fill="#0f172a">{esc(mname)}</text>')
        p.append(f'<text x="{mx0-10}" y="{rcy+13:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.8" fill="#0284c7" font-weight="600">{esc(mspd)}</text>')
        y0 = rcy - (2 * bh + gap) / 2.0
        for b_i, (val, col) in enumerate([(vp, "#38bdf8"), (vs, "#2563eb")]):
            bw_px = (val / mmax) * mw
            yy = y0 + b_i * (bh + gap)
            p.append(f'<rect x="{mx0}" y="{yy:.1f}" width="{bw_px:.1f}" height="{bh}" rx="3.5" fill="{col}"/>')
            p.append(f'<text x="{mx0 + bw_px + 6:.1f}" y="{yy + 10.5:.1f}" font-family="{FONT}" font-size="10" font-weight="700" fill="#1e293b">{val:.1f} GiB</text>')

    p.append(f'<text x="28" y="{H-14}" font-family="{FONT}" font-size="10.8" fill="#64748b">'
             f'*Qwen4: 28.4/28.9 GiB with automatic zero-copy PLE host mapping (&lt;48 GiB GPUs), or 39.1/39.6 GiB all-HBM on 80 GiB · --kv q8 halves KV bytes/tok</text>')
    p.append("</svg>")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", encoding="utf-8").write("\n".join(p) + "\n")
    return path


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(root, "docs", "assets")
    for fn, name in [
        (emit_decode_chart, "benchmark-decode.svg"),
        (emit_speedup_chart, "benchmark-speedup.svg"),
        (emit_scaling_chart, "benchmark-scaling.svg"),
    ]:
        print("wrote", fn(os.path.join(out, name)))

if __name__ == "__main__":
    main()
