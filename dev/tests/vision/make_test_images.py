# Generates the local test images (no downloads): PNG + raw RGB. Sizes are multiples of 32 so no resizing is involved.
import sys, os
from PIL import Image, ImageDraw, ImageFont
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(p): return ImageFont.truetype(p, sz)
    return ImageFont.load_default()
def save(im, name):
    im.save(f"{out}/{name}.png"); open(f"{out}/{name}.rgb", "wb").write(im.convert("RGB").tobytes()); print(name, im.size)
im = Image.new("RGB", (448, 448), "white"); d = ImageDraw.Draw(im); d.text((40, 150), "HELLO 42", fill="black", font=font(90)); d.text((60, 300), "demo image", fill=(200, 0, 0), font=font(48)); save(im, "text_448")
im = Image.new("RGB", (640, 480), (235, 245, 255)); d = ImageDraw.Draw(im)
d.ellipse((60, 60, 260, 260), fill=(220, 30, 30)); d.rectangle((300, 80, 500, 280), fill=(30, 60, 220)); d.polygon([(150, 440), (260, 300), (370, 440)], fill=(30, 170, 60)); d.text((420, 380), "3 shapes", fill="black", font=font(36)); save(im, "shapes_640x480")
im = Image.new("RGB", (512, 384), "white"); d = ImageDraw.Draw(im); d.line((60, 330, 480, 330), fill="black", width=3); d.line((60, 330, 60, 40), fill="black", width=3)
for i, (hgt, col) in enumerate([(90, "tomato"), (200, "royalblue"), (150, "seagreen"), (260, "gold")]):
    x0 = 90 + i * 100; d.rectangle((x0, 330 - hgt, x0 + 70, 330), fill=col); d.text((x0 + 18, 335), "ABCD"[i], fill="black", font=font(28))
d.text((140, 8), "Sales per quarter", fill="black", font=font(28)); save(im, "chart_512x384")
im = Image.new("RGB", (320, 320), (255, 255, 255)); d = ImageDraw.Draw(im)
for i in range(8):
    for j in range(8): d.rectangle((i * 40, j * 40, i * 40 + 39, j * 40 + 39), fill=((i * 32) % 256, (j * 32) % 256, ((i + j) * 16) % 256))
save(im, "grid_320")
