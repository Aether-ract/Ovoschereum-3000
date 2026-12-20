#!/usr/bin/env python3
from PIL import Image, ImageDraw, ImageFilter
import math, os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "res")
S = 2048
DARK = (13, 19, 28, 255)
ORANGE = (255, 138, 61, 255)
ORANGE_D = (222, 92, 33, 255)
ORANGE_L = (255, 181, 103, 255)
LIME = (198, 255, 61, 255)
LIME_D = (128, 196, 37, 255)
GREEN = (74, 196, 92, 255)
GREEN_D = (35, 122, 63, 255)
WHITE = (255, 255, 245, 255)
PINK = (255, 112, 145, 255)


def rounded_mask(size, radius):
    m = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(m)
    d.rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=255)
    return m


def make_background(size):
    # неоново-салатовая лаборатория с сеткой и точками
    img = Image.new("RGBA", (size, size), LIME)
    d = ImageDraw.Draw(img)
    # мягкий градиент
    for y in range(size):
        t = y / max(1, size - 1)
        col = (
            int(205 - 22 * t),
            int(255 - 15 * t),
            int(70 + 18 * t),
            255,
        )
        d.line([(0, y), (size, y)], fill=col)
    # косые полосы
    step = max(24, size // 14)
    for x in range(-size, size * 2, step):
        d.line([(x, 0), (x - size, size)], fill=(30, 60, 30, 20), width=max(4, size // 90))
    # сетка
    grid = max(24, size // 12)
    for x in range(0, size, grid):
        d.line([(x, 0), (x, size)], fill=(20, 40, 20, 18), width=max(2, size // 256))
    for y in range(0, size, grid):
        d.line([(0, y), (size, y)], fill=(20, 40, 20, 18), width=max(2, size // 256))
    # тёмные точки
    for yy in range(grid // 2, size, grid):
        for xx in range(grid // 2, size, grid):
            r = max(3, size // 150)
            d.ellipse((xx - r, yy - r, xx + r, yy + r), fill=(20, 40, 20, 32))
    return img


def draw_mascot(size, with_bg=False):
    # рисуем в 2x и уменьшаем для сглаживания
    big = size * 2
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = big // 2
    top = int(big * 0.285)
    bottom = int(big * 0.885)
    half = int(big * 0.205)
    ow = max(8, int(big * 0.014))

    # листья (сзади)
    leaves = [
        (cx - half * 0.55, top + big * 0.02, cx - half * 1.25, top - big * 0.16, cx - half * 0.9, top - big * 0.22),
        (cx - half * 0.2, top - big * 0.01, cx - half * 0.35, top - big * 0.24, cx + half * 0.02, top - big * 0.20),
        (cx + half * 0.25, top, cx + half * 0.8, top - big * 0.22, cx + half * 1.05, top - big * 0.15),
        (cx + half * 0.55, top + big * 0.03, cx + half * 1.35, top - big * 0.06, cx + half * 1.15, top + big * 0.08),
    ]
    for (x0, y0, x1, y1, x2, y2) in leaves:
        poly = [(x0, y0), (x1, y1), (x2, y2)]
        d.polygon(poly, fill=GREEN_D, outline=DARK, width=ow)
        d.polygon([(x0, y0), (x1, y1), ((x1 + x2) / 2, (y1 + y2) / 2)], fill=GREEN)
    # прожилки
    for (x0, y0, x1, y1, x2, y2) in leaves:
        d.line([(x0, y0), ((x1 + x2) / 2, (y1 + y2) / 2)], fill=DARK, width=max(3, ow // 3))

    # силуэт морковки: верхняя дуга + сужение к низу
    top_center_y = top + int(big * 0.075)
    rx = half
    ry = int(big * 0.095)
    right = []
    left = []
    for i in range(31):
        t = i / 30.0
        y = top_center_y + int((bottom - top_center_y) * t)
        taper = (1.0 - t) ** 0.72
        wobble = int(math.sin(t * 8.0) * big * 0.004 * t)
        right.append((cx + int(rx * taper) + wobble, y))
        left.append((cx - int(rx * taper) + wobble, y))
    arc = []
    for i in range(41):
        a = math.pi + math.pi * i / 40.0
        arc.append((cx + int(rx * math.cos(a)), top_center_y + int(ry * math.sin(a))))
    silhouette = arc + right[1:] + [(cx, bottom + int(big * 0.02))] + list(reversed(left[1:]))
    # контур
    d.line(silhouette + [silhouette[0]], fill=DARK, width=ow, joint="curve")
    # заливка чуть меньше
    d.polygon(silhouette, fill=ORANGE)
    d.line(silhouette + [silhouette[0]], fill=DARK, width=ow, joint="curve")

    # блик слева
    shine = []
    for i in range(24):
        t = 0.12 + 0.55 * i / 23.0
        y = top_center_y + int((bottom - top_center_y) * t)
        taper = (1.0 - t) ** 0.72
        shine.append((cx - int(rx * taper * 0.72), y))
    d.line(shine, fill=ORANGE_L, width=max(6, int(ow * 1.5)))

    # полоски морковки
    for k in range(5):
        yy = top_center_y + int((bottom - top_center_y) * (0.34 + k * 0.11))
        taper = (1.0 - (yy - top_center_y) / (bottom - top_center_y)) ** 0.72
        w = int(rx * taper * 0.55)
        d.arc((cx - w, yy - big * 0.018, cx + w, yy + big * 0.018), 200, 340,
              fill=ORANGE_D, width=max(4, ow // 2))

    # шов через лоб
    scar_y = top_center_y + int(big * 0.115)
    d.line([(cx - int(rx * 0.62), scar_y - big * 0.012),
            (cx + int(rx * 0.62), scar_y + big * 0.012)], fill=DARK, width=max(5, ow // 2))
    for k in range(6):
        x = cx - int(rx * 0.52) + int(rx * 1.04 * k / 5.0)
        d.line([(x - big * 0.012, scar_y - big * 0.028),
                (x + big * 0.012, scar_y + big * 0.028)], fill=DARK, width=max(3, ow // 3))

    # глаза-крестики
    eye_y = top_center_y + int(big * 0.245)
    eye_dx = int(rx * 0.42)
    eye_r = int(big * 0.045)
    for ex in (cx - eye_dx, cx + eye_dx):
        d.ellipse((ex - eye_r, eye_y - eye_r, ex + eye_r, eye_y + eye_r), fill=WHITE, outline=DARK, width=max(4, ow // 2))
        q = int(eye_r * 0.62)
        d.line([(ex - q, eye_y - q), (ex + q, eye_y + q)], fill=DARK, width=max(5, ow // 2))
        d.line([(ex + q, eye_y - q), (ex - q, eye_y + q)], fill=DARK, width=max(5, ow // 2))

    # румянец
    blush_y = eye_y + int(big * 0.065)
    for ex in (cx - int(rx * 0.64), cx + int(rx * 0.64)):
        d.ellipse((ex - big * 0.035, blush_y - big * 0.018, ex + big * 0.035, blush_y + big * 0.022),
                  fill=(255, 90, 120, 130))

    # рот: кривая улыбка и язык
    mouth_y = eye_y + int(big * 0.12)
    mw = int(rx * 0.36)
    d.arc((cx - mw, mouth_y - big * 0.035, cx + mw, mouth_y + big * 0.075), 15, 165,
          fill=DARK, width=max(5, ow // 2))
    d.ellipse((cx - big * 0.035, mouth_y + big * 0.02, cx + big * 0.035, mouth_y + big * 0.065),
              fill=PINK, outline=DARK, width=max(3, ow // 3))

    # слюна
    d.line([(cx + int(rx * 0.24), mouth_y + big * 0.045),
            (cx + int(rx * 0.27), mouth_y + big * 0.095)], fill=(160, 235, 255, 210),
           width=max(4, ow // 2))
    d.ellipse((cx + int(rx * 0.235), mouth_y + big * 0.088,
               cx + int(rx * 0.305), mouth_y + big * 0.118), fill=(160, 235, 255, 210))

    # кибер-антенна
    ax = cx + int(rx * 0.55)
    ay = top_center_y - int(ry * 0.4)
    d.line([(ax, ay), (ax + big * 0.05, ay - big * 0.09)], fill=DARK, width=max(5, ow // 2))
    d.ellipse((ax + big * 0.035, ay - big * 0.115, ax + big * 0.075, ay - big * 0.075),
              fill=LIME, outline=DARK, width=max(3, ow // 3))
    d.ellipse((ax + big * 0.047, ay - big * 0.103, ax + big * 0.063, ay - big * 0.087), fill=WHITE)

    # бинт
    bx = cx - int(rx * 0.75)
    by = top_center_y + int(big * 0.19)
    d.rounded_rectangle((bx - big * 0.055, by - big * 0.018, bx + big * 0.055, by + big * 0.018),
                        radius=big * 0.01, fill=(255, 245, 205, 255), outline=DARK, width=max(3, ow // 3))
    d.line([(bx - big * 0.035, by), (bx + big * 0.035, by)], fill=(230, 190, 150, 255), width=max(2, ow // 4))

    img = img.resize((size, size), Image.LANCZOS)
    if with_bg:
        bg = make_background(size)
        # маска-скругление для легаси-иконки
        mask = rounded_mask(size, int(size * 0.22))
        bg.paste(img, (0, 0), img)
        bg.putalpha(mask)
        return bg
    return img


def main():
    fg = draw_mascot(S, with_bg=False)
    # foreground в safe zone: уменьшаем до 78%
    fg2 = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    small = fg.resize((int(S * 0.80), int(S * 0.80)), Image.LANCZOS)
    fg2.paste(small, ((S - small.width) // 2, (S - small.height) // 2), small)
    fg2.save(os.path.join(BASE, "icon_preview.png"))

    bg = make_background(S)
    bg.save(os.path.join(BASE, "icon_bg_preview.png"))

    legacy = draw_mascot(S, with_bg=True)
    legacy.save(os.path.join(BASE, "icon_legacy_preview.png"))

    sizes = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}
    fg_sizes = {"mdpi": 108, "hdpi": 162, "xhdpi": 216, "xxhdpi": 324, "xxxhdpi": 432}
    for dens, px in sizes.items():
        out = os.path.join(RES, "mipmap-" + dens)
        os.makedirs(out, exist_ok=True)
        legacy.resize((px, px), Image.LANCZOS).save(os.path.join(out, "ic_launcher.png"))
        bg.resize((px, px), Image.LANCZOS).save(os.path.join(out, "ic_launcher_background.png"))
        fg2.resize((fg_sizes[dens], fg_sizes[dens]), Image.LANCZOS).save(
            os.path.join(out, "ic_launcher_foreground.png"))
    print("icons ready")


if __name__ == "__main__":
    main()
