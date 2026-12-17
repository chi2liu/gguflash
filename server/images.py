# GGUFlash server — image input (Qwen3-VL style tower: patch 16, merge 2 -> 32-pixel factor).
"""Image parts of chat requests: loading (data: URLs; local files only under --image-root; remote URLs refused), EXIF orientation,
alpha composited on white, smart resize to multiples of 32 inside a pixel budget, written as raw RGB for the engine (GENV). Needs Pillow."""
import base64, io, math, os, tempfile

FACTOR = 32; MIN_PIXELS = 65536; MAX_ASPECT = 200; IMG_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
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
def prepare_image(raw, max_pixels):
    """-> (h, w, path of a raw uint8 RGB file); runs in a worker thread"""
    from PIL import Image, ImageOps
    try:
        im = Image.open(io.BytesIO(raw)); im.load()
        if im.width * im.height > 64 * 1024 * 1024: raise ImageError("source image exceeds the pixel limit")
        im = ImageOps.exif_transpose(im)
        if im.has_transparency_data: rgba = im.convert("RGBA"); bg = Image.new("RGB", rgba.size, (255, 255, 255)); bg.paste(rgba, mask=rgba); im = bg
        else: im = im.convert("RGB")
        h, w = smart_resize(im.height, im.width, max_pixels)
        if (im.height, im.width) != (h, w): im = im.resize((w, h), Image.Resampling.BICUBIC)
        fd, path = tempfile.mkstemp(prefix="vimg_", suffix=".rgb"); os.write(fd, im.tobytes()); os.close(fd)
        return h, w, path
    except ImageError: raise
    except Exception as e: raise ImageError("image could not be processed: " + str(e))
