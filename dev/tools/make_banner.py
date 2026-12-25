#!/usr/bin/env python3
"""Draw the GGUFlash banner: banner.svg (vector, for the README) and banner.png (for PyPI).

One design, two backends, sharing every coordinate, so the vector and raster versions
cannot drift apart. Requires Pillow and numpy for the PNG only; the SVG is stdlib-only.
"""
import argparse, os

W, H = 1600, 460
BG0, BG1 = "#05070f", "#0d1830"          # background gradient
GLOW_C, GLOW_RX, GLOW_RY = (392, 236), 560, 330
CYAN, VIOLET = (0x22, 0xd3, 0xee), (0x8b, 0x5c, 0xf6)
RULE_W = 506
INK, DIM, ACCENT, FAINT = "#e9eefc", "#9fb3d4", "#67e8f9", "#7c8fb0"
FONT = ('DejaVu Sans, Verdana, Segoe UI, system-ui, -apple-system, '
        'Helvetica, Arial, sans-serif')
MARK, MARK_SIZE, MARK_X, MARK_Y = "GGUFlash", 166, 96, 240
RULE_Y, TAG_Y, STAT_Y, SUB_Y = 272, 332, 384, 428
TAG = "Lossless speculative decoding for quantized GGUF models"
STAT = "2.2\u20137.7\u00d7 faster than llama.cpp \u2014 byte-identical output"
SUB = "Qwen3.8-27B \u00b7 Qwen3.6-35B-A3B \u00b7 Qwen4-35B-A3B \u00b7 Muse-Glimmer-1.5-30B \u00b7 Inkling-2-Mini"
DIAG_TOP, DIAG_BOT = "one verification pass", "4 of 8 drafted tokens accepted per pass"
CELLS, CELL_W, CELL_H, CELL_GAP, CELL_ACC, CELL_X, CELL_Y = 8, 46, 62, 12, 4, 1062, 180


def lerp3(t, stops):
    """stops = [(pos, (r,g,b)), ...] sorted by pos."""
    for i in range(len(stops) - 1):
        (p0, c0), (p1, c1) = stops[i], stops[i + 1]
        if t <= p1 or i == len(stops) - 2:
            u = 0.0 if p1 == p0 else min(max((t - p0) / (p1 - p0), 0.0), 1.0)
            return tuple(c0[j] + (c1[j] - c0[j]) * u for j in range(3))
    return stops[-1][1]


def rgba(hexs, a=1.0):
    h = hexs.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (int(round(a * 255)),)


def cells():
    return [(CELL_X + i * (CELL_W + CELL_GAP), CELL_Y) for i in range(CELLS)]


def diag_row_width():
    return CELLS * CELL_W + (CELLS - 1) * CELL_GAP


# --------------------------------------------------------------------- SVG

def emit_svg(path):
    c, rw = cells(), diag_row_width()
    mid = CELL_X + rw / 2
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         f'aria-label="GGUFlash \u2014 {TAG}. {STAT}.">',
         '<defs>',
         f'<linearGradient id="bg" x1="0" y1="0" x2="0.62" y2="1">'
         f'<stop offset="0" stop-color="{BG0}"/><stop offset="1" stop-color="{BG1}"/></linearGradient>',
         f'<radialGradient id="glow" cx="0.5" cy="0.5" r="0.5">'
         f'<stop offset="0" stop-color="#22d3ee" stop-opacity="0.30"/>'
         f'<stop offset="0.42" stop-color="#1f9fd4" stop-opacity="0.10"/>'
         f'<stop offset="1" stop-color="#0d1830" stop-opacity="0"/></radialGradient>',
         f'<linearGradient id="word" x1="0" y1="0" x2="1" y2="0.35">'
         f'<stop offset="0" stop-color="#7dd3fc"/><stop offset="0.45" stop-color="#22d3ee"/>'
         f'<stop offset="1" stop-color="#a78bfa"/></linearGradient>',
         f'<linearGradient id="rule" x1="0" y1="0" x2="1" y2="0">'
         f'<stop offset="0" stop-color="#22d3ee"/><stop offset="0.55" stop-color="#8b5cf6"/>'
         f'<stop offset="1" stop-color="#8b5cf6" stop-opacity="0"/></linearGradient>',
         f'<linearGradient id="sheen" x1="0" y1="0" x2="0" y2="1">'
         f'<stop offset="0" stop-color="#2e4e84" stop-opacity="0"/>'
         f'<stop offset="0.5" stop-color="#2e4e84" stop-opacity="0.13"/>'
         f'<stop offset="1" stop-color="#2e4e84" stop-opacity="0"/></linearGradient>',
         f'<linearGradient id="bar" x1="0" y1="0" x2="1" y2="0">'
         f'<stop offset="0" stop-color="#22d3ee"/><stop offset="0.4" stop-color="#8b5cf6"/>'
         f'<stop offset="0.8" stop-color="#3b2f7a"/><stop offset="1" stop-color="#0b1424"/></linearGradient>',
         f'<linearGradient id="ok" x1="0" y1="0" x2="0" y2="1">'
         f'<stop offset="0" stop-color="#7ff0ff"/><stop offset="1" stop-color="#0891a8"/></linearGradient>',
         f'<pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">'
         f'<path d="M40 0H0V40" fill="none" stroke="#ffffff" stroke-opacity="0.032" stroke-width="1"/></pattern>',
         '</defs>',
         f'<rect width="{W}" height="{H}" fill="url(#bg)"/>',
         f'<ellipse cx="{GLOW_C[0]}" cy="{GLOW_C[1]}" rx="{GLOW_RX}" ry="{GLOW_RY}" fill="url(#glow)"/>',
         f'<rect width="{W}" height="{H}" fill="url(#grid)"/>',
         f'<g transform="rotate(-23 {W/2} {H/2})"><rect x="-200" y="{H*0.60}" width="{W+400}" height="150" fill="url(#sheen)"/></g>',
         f'<text x="{MARK_X}" y="{MARK_Y}" font-family="{FONT}" font-size="{MARK_SIZE}" font-weight="bold" '
         f'letter-spacing="-3" fill="url(#word)">{MARK}</text>',
         f'<rect x="{MARK_X + 1}" y="{RULE_Y}" width="{RULE_W}" height="5" rx="2.5" fill="url(#rule)"/>',
         f'<text x="{MARK_X + 1}" y="{TAG_Y}" font-family="{FONT}" font-size="30" fill="{DIM}">{TAG}</text>',
         f'<text x="{MARK_X + 1}" y="{STAT_Y}" font-family="{FONT}" font-size="27" font-weight="bold" '
         f'fill="{ACCENT}">{STAT}</text>',
         f'<text x="{MARK_X + 1}" y="{SUB_Y}" font-family="{FONT}" font-size="20" fill="{FAINT}">{SUB}</text>',
         f'<text x="{mid:.0f}" y="150" font-family="{FONT}" font-size="24" fill="#7dd3fc" '
         f'text-anchor="middle">{DIAG_TOP}</text>']
    for i, (x, y) in enumerate(c):
        if i < CELL_ACC:
            p.append(f'<rect x="{x}" y="{y}" width="{CELL_W}" height="{CELL_H}" rx="9" fill="url(#ok)"/>')
        else:
            p.append(f'<rect x="{x}" y="{y}" width="{CELL_W}" height="{CELL_H}" rx="9" fill="#0a1324" '
                     f'stroke="#3a4d70" stroke-width="2" stroke-dasharray="5 5"/>')
    ax0, ax1 = c[0][0] - 8, c[CELL_ACC - 1][0] + CELL_W + 8
    p += [f'<rect x="{ax0}" y="{CELL_Y - 8}" width="{ax1 - ax0}" height="{CELL_H + 16}" rx="13" '
          f'fill="#22d3ee" fill-opacity="0.07" stroke="#22d3ee" stroke-width="3"/>',
          f'<text x="{mid:.0f}" y="{CELL_Y + CELL_H + 52}" font-family="{FONT}" font-size="24" fill="#8aa0c0" '
          f'text-anchor="middle">{DIAG_BOT}</text>',
          f'<rect x="0" y="{H - 5}" width="{W}" height="5" fill="url(#bar)"/>',
          '</svg>', '']
    out = "\n".join(p)
    import xml.etree.ElementTree as ET
    root = ET.fromstring(out)
    stray = []
    for el in root.iter():
        if el.tag.endswith(("text", "tspan")):
            continue
        for v in (el.text, el.tail):
            if v and v.strip():
                stray.append(v.strip())
    assert not stray, f"stray text in svg: {stray[:3]}"
    open(path, "w").write(out)
    return path


# --------------------------------------------------------------------- PNG

def render_png(png_path, scale=3, out_w=1280):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    def font(size, bold=False):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        for d in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
            if os.path.exists(d + name):
                return ImageFont.truetype(d + name, int(size * scale))
        raise SystemExit("DejaVu fonts not found")

    w, h = W * scale, H * scale
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # background: linear gradient on the t = 0.62*x + 1*y axis
    g = (xx / w) * 0.62 + (yy / h)
    g = np.clip(g / 1.62, 0, 1)
    c0, c1 = rgba(BG0)[:3], rgba(BG1)[:3]
    img = np.zeros((h, w, 3), np.float32)
    for i in range(3):
        img[..., i] = c0[i] + (c1[i] - c0[i]) * g
    # glow: gaussian falloff in elliptical coordinates
    r = np.sqrt(((xx - GLOW_C[0] * scale) / (GLOW_RX * scale)) ** 2 +
                ((yy - GLOW_C[1] * scale) / (GLOW_RY * scale)) ** 2)
    a = np.clip(1 - r, 0, 1) ** 1.55 * 0.46
    for i, v in enumerate(rgba("#22d3ee")[:3]):
        img[..., i] = img[..., i] * (1 - a) + v * a
    # grid, then a diagonal sheen
    step = 40 * scale
    ln = (xx % step < scale) | (yy % step < scale)
    img[ln] = img[ln] * 0.955 + 255 * 0.038
    u = (yy / h) - (1 - xx / w) * 0.42
    band = np.exp(-(((u - 0.66) / 0.20) ** 2))[..., None]
    img += band * np.array([46, 78, 132], np.float32) * 0.055
    vig = 1.0 - 0.30 * (((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2) * 2.4)
    img *= np.clip(vig, 0.58, 1.0)[..., None]
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil, "RGBA")

    def put(text, x, y, size, fill, bold=False, anchor="ls"):
        d.text((x * scale, y * scale), text, font=font(size, bold), fill=fill, anchor=anchor)

    # wordmark: a mask filled with a horizontal cyan to violet gradient
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((MARK_X * scale, MARK_Y * scale), MARK,
                              font=font(MARK_SIZE, True), fill=255, anchor="ls")
    bbox = mask.getbbox()
    gimg = np.zeros((h, w, 3), np.uint8)
    stops = [(0.0, rgba("#7dd3fc")[:3]), (0.45, rgba("#22d3ee")[:3]), (1.0, rgba("#a78bfa")[:3])]
    fx = (xx - bbox[0]) / max(bbox[2] - bbox[0], 1)
    cols = np.zeros((h, w, 3), np.uint8)
    for i in range(3):
        cols[..., i] = np.clip(np.vectorize(lambda u: lerp3(u, stops)[i])(np.clip(fx, 0, 1)), 0, 255).astype(np.uint8)
    pil.paste(Image.fromarray(cols), (0, 0), mask)
    d = ImageDraw.Draw(pil, "RGBA")

    for i in range(RULE_W):
        f = i / RULE_W
        col = lerp3(min(f / 0.55, 1), [(0, rgba("#22d3ee")[:3]), (1, rgba("#8b5cf6")[:3])])
        al = 255 if f < 0.55 else int(255 * (1 - (f - 0.55) / 0.45) ** 0.8)
        d.rectangle([(MARK_X + 1 + i) * scale, RULE_Y * scale, (MARK_X + 2 + i) * scale, (RULE_Y + 5) * scale],
                    fill=tuple(int(v) for v in col) + (al,))
    put(TAG, MARK_X + 1, TAG_Y, 30, DIM)
    put(STAT, MARK_X + 1, STAT_Y, 27, ACCENT, True)
    put(SUB, MARK_X + 1, SUB_Y, 20, FAINT)

    c, rw = cells(), diag_row_width()
    mid = CELL_X + rw / 2
    put(DIAG_TOP, mid, 150, 22, "#7dd3fc", anchor="ms")
    for i, (x, y) in enumerate(c):
        box = [x * scale, y * scale, (x + CELL_W) * scale, (y + CELL_H) * scale]
        if i < CELL_ACC:
            arr = np.zeros((CELL_H * scale, CELL_W * scale, 4), np.uint8)
            for k in range(CELL_H * scale):
                col = lerp3(k / (CELL_H * scale), [(0, rgba("#7ff0ff")[:3]), (1, rgba("#0891a8")[:3])])
                arr[k, :, :3] = np.clip(col, 0, 255).astype(np.uint8)
            arr[..., 3] = 255
            cell = Image.fromarray(arr, "RGBA")
            cmask = Image.new("L", cell.size, 0)
            ImageDraw.Draw(cmask).rounded_rectangle([0, 0, cell.size[0] - 1, cell.size[1] - 1],
                                                    radius=9 * scale, fill=255)
            pil.paste(cell, (int(box[0]), int(box[1])), cmask)
        else:
            d.rounded_rectangle(box, radius=9 * scale, fill=(10, 19, 36, 255),
                                outline=(58, 77, 112, 255), width=2 * scale)
    ax0, ax1 = c[0][0] - 8, c[CELL_ACC - 1][0] + CELL_W + 8
    d.rounded_rectangle([ax0 * scale, (CELL_Y - 8) * scale, ax1 * scale, (CELL_Y + CELL_H + 8) * scale],
                        radius=13 * scale, fill=(34, 211, 238, 18), outline=rgba("#22d3ee", 1.0), width=3 * scale)
    put(DIAG_BOT, mid, CELL_Y + CELL_H + 52, 22, "#8aa0c0", anchor="ms")
    for i in range(W):
        f = i / W
        col = lerp3(f / 0.4, [(0, rgba("#22d3ee")[:3]), (1, rgba("#8b5cf6")[:3])]) if f < 0.4 else \
            lerp3((f - 0.4) / 0.6, [(0, rgba("#8b5cf6")[:3]), (1, rgba("#0b1424")[:3])])
        d.rectangle([i * scale, (H - 5) * scale, (i + 1) * scale, H * scale],
                    fill=tuple(int(v) for v in col) + (255,))

    if out_w and out_w < W:
        pil = pil.resize((out_w, round(H * out_w / W)), Image.LANCZOS)
    pil.convert("RGB").save(png_path, optimize=True)
    return png_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out-dir", default=".")
    ap.add_argument("--png-width", type=int, default=1280)
    a = ap.parse_args()
    print("wrote", emit_svg(os.path.join(a.out_dir, "banner.svg")))
    try:
        print("wrote", render_png(os.path.join(a.out_dir, "banner.png"), out_w=a.png_width))
    except ImportError as e:
        print("png skipped (need Pillow and numpy):", e)
