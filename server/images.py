# GGUFlash server — image input (Qwen3-VL 32px factor; Muse-Glimmer 28px factor; Inkling2V 40px factor).
"""Image parts of chat requests: loading (data: URLs; local files only under --image-root; remote URLs refused), EXIF orientation,
alpha composited on white, aspect-preserving resize to the vision tower's patch grid inside a pixel budget, written as raw RGB for the engine (GENV). Needs Pillow."""
import base64, io, math, os, tempfile

FACTOR = 32; MIN_PIXELS = 65536; MAX_ASPECT = 200; IMG_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
MUSE_PATCH = 28; MUSE_MAX_TOKENS = 4096; INKLING_PATCH = 40
class ImageError(ValueError): pass
def smart_resize(h, w, max_pixels):
    """Qwen2-VL/3-VL smart resize: sides rounded (half to even) to multiples of 32, inside [MIN_PIXELS, max_pixels], aspect ratio kept as closely as possible."""
    if h <= 0 or w <= 0: raise ImageError("image dimensions must be positive")
    if max(h, w) / min(h, w) > MAX_ASPECT: raise ImageError(f"absolute aspect ratio must be at most {MAX_ASPECT}")
    hb, wb = round(h / FACTOR) * FACTOR, round(w / FACTOR) * FACTOR
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels); hb = max(FACTOR, math.floor(h / beta / FACTOR) * FACTOR); wb = max(FACTOR, math.floor(w / beta / FACTOR) * FACTOR)
    elif hb * wb < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (h * w)); hb = math.ceil(h * beta / FACTOR) * FACTOR; wb = math.ceil(w * beta / FACTOR) * FACTOR
    while hb * wb > max_pixels:
        if hb >= wb and hb > FACTOR: hb -= FACTOR
        else: wb -= FACTOR
    return max(FACTOR, hb), max(FACTOR, wb)
def muse_resize(h, w, max_pixels):
    """Muse-Glimmer ViT resize (patch 14, 2x2 pixel-unshuffle -> 28px factor): aspect-preserving grid within min(4096, max_pixels // 784) tokens."""
    if h <= 0 or w <= 0: raise ImageError("image dimensions must be positive")
    if max(h, w) / min(h, w) > MAX_ASPECT: raise ImageError(f"absolute aspect ratio must be at most {MAX_ASPECT}")
    max_tokens = min(MUSE_MAX_TOKENS, max(1, max_pixels // (MUSE_PATCH * MUSE_PATCH)))
    gh, gw = max(1, round(h / MUSE_PATCH)), max(1, round(w / MUSE_PATCH))
    if gh * gw > max_tokens:
        scale = math.sqrt(max_tokens / (h * w / (MUSE_PATCH * MUSE_PATCH)))
        gh = max(1, math.floor(h * scale / MUSE_PATCH)); gw = max(1, math.floor(w * scale / MUSE_PATCH))
        while gh * gw > max_tokens:
            if gh >= gw and gh > 1: gh -= 1
            else: gw -= 1
    return gh * MUSE_PATCH, gw * MUSE_PATCH
def inkling_resize(h, w, max_pixels):
    """Inkling2V ViT resize (patch 20, 2x2 merge -> 40px factor): 40px-aligned grid within max_pixels."""
    if h <= 0 or w <= 0: raise ImageError("image dimensions must be positive")
    if max(h, w) / min(h, w) > MAX_ASPECT: raise ImageError(f"absolute aspect ratio must be at most {MAX_ASPECT}")
    max_tokens = max(1, max_pixels // (INKLING_PATCH * INKLING_PATCH))
    gh, gw = max(1, math.ceil(h / INKLING_PATCH)), max(1, math.ceil(w / INKLING_PATCH))
    if gh * gw > max_tokens:
        scale = math.sqrt(max_tokens / ((h / INKLING_PATCH) * (w / INKLING_PATCH)))
        gh = max(1, math.floor(h * scale / INKLING_PATCH)); gw = max(1, math.floor(w * scale / INKLING_PATCH))
        while gh * gw > max_tokens:
            if gh >= gw and gh > 1: gh -= 1
            else: gw -= 1
    return gh * INKLING_PATCH, gw * INKLING_PATCH
def load_image_bytes(url, image_root):
    if url.startswith("data:"):
        try: head, b64 = url.split(",", 1); raw = base64.b64decode(b64, validate=False)
        except Exception: raise ImageError("image data URL is not valid base64")
    elif url.startswith(("http://", "https://")): raise ImageError("remote image URLs are not fetched; send a data: URL")
    else:
        path = os.path.realpath(url[7:] if url.startswith("file://") else url)
        if not image_root or not path.startswith(os.path.realpath(image_root) + os.sep): raise ImageError("local image files are only served from --image-root")
        raw = open(path, "rb").read()
    if len(raw) > 32 * 1024 * 1024: raise ImageError("image exceeds the size limit")
    return raw
def prepare_image(raw, max_pixels, family="qwen"):
    """-> (h, w, path of a raw uint8 RGB file); runs in a worker thread"""
    from PIL import Image, ImageOps
    try:
        im = Image.open(io.BytesIO(raw)); im.load()
        if im.width * im.height > 64 * 1024 * 1024: raise ImageError("source image exceeds the pixel limit")
        im = ImageOps.exif_transpose(im)
        if im.has_transparency_data: rgba = im.convert("RGBA"); bg = Image.new("RGB", rgba.size, (255, 255, 255)); bg.paste(rgba, mask=rgba); im = bg
        else: im = im.convert("RGB")
        if family == "muse":
            h, w = muse_resize(im.height, im.width, max_pixels); resample = Image.Resampling.LANCZOS
            if (im.height, im.width) != (h, w): im = im.resize((w, h), resample)
        elif family == "inkling":
            h, w = inkling_resize(im.height, im.width, max_pixels)
            if math.ceil(im.height / INKLING_PATCH) * math.ceil(im.width / INKLING_PATCH) > max(1, max_pixels // (INKLING_PATCH * INKLING_PATCH)):
                im = im.resize((w, h), Image.Resampling.BICUBIC)
            elif (im.height, im.width) != (h, w):
                pad = Image.new("RGB", (w, h), (0, 0, 0)); pad.paste(im, (0, 0)); im = pad
        else:
            h, w = smart_resize(im.height, im.width, max_pixels); resample = Image.Resampling.BICUBIC
            if (im.height, im.width) != (h, w): im = im.resize((w, h), resample)
        fd, path = tempfile.mkstemp(prefix="vimg_", suffix=".rgb"); os.write(fd, im.tobytes()); os.close(fd)
        return h, w, path
    except ImageError: raise
    except Exception as e: raise ImageError("image could not be processed: " + str(e))
