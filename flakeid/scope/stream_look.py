"""Pictures labelled as Olympus Stream labels its saved pictures (glovebox BX53M + DP22), so a scan's 100x and 5x
pictures can be put beside Stream's own: turned 180 deg as Stream shows the camera picture, "Magnification:   63 x"
in yellow at the bottom left (the objective x Stream's 0.63 camera adapter), and at the bottom right a white box with
a bracket of a round length (1-2-5 um, the one nearest 170 px: 10 um at 100x, 20 at 50x, 100 at 10x, 200 at 5x) and
its value.  Measured on Stream's own pictures of 2026-11/12 (1920 x 1440): box 180 x 28 px, 10 px from the right and
bottom edges, the bracket's ticks 170 px apart at 100x.  Other picture sizes are scaled from those numbers.
mark_flakes circles and numbers flakes (the NiPS3 page's 5x pictures only; the scan program's files are as Stream
saves them, nothing drawn on the picture)."""
from __future__ import annotations

import os

import numpy as np

STREAM_ADAPTER = 0.63          # Stream's "Magnification" = objective x 0.63 (100x -> 63 x, 5x -> 3.15 x)
BAR_PX = 170.0                 # Stream's bracket length (its ticks' centres) at 1920 px wide
FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")


def _font(names, size):
    from PIL import ImageFont
    for n in names:
        try:
            return ImageFont.truetype(os.path.join(FONTS, n), size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def bar_length(um_per_px, target_px=BAR_PX):
    """(um, px): the 1-2-5 length nearest target_px pixels, and its length in pixels."""
    best = None
    for e in range(-2, 5):
        for m in (1, 2, 5):
            v = m * 10.0 ** e
            px = v / um_per_px
            if best is None or abs(np.log(px / target_px)) < abs(np.log(best[1] / target_px)):
                best = (v, px)
    return best


def mark_flakes(img, marks):
    """Circles each flake on img (BGR, changed in place) and writes its number beside it, yellow on a black edge, as
    the NiPS3 page shows them; marks: [(x px, y px, text)]."""
    import cv2
    W = img.shape[1]
    fs = W / 1920.0
    r_ = max(6, int(40 * fs))
    for x, y, txt in marks:
        p = (int(round(x)), int(round(y)))
        cv2.circle(img, p, r_, (0, 0, 0), max(2, int(5 * fs)), cv2.LINE_AA)
        cv2.circle(img, p, r_, (0, 230, 255), max(1, int(3 * fs)), cv2.LINE_AA)
        org = (p[0] + r_ + 4, p[1] + int(10 * fs))
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * fs, (0, 0, 0), max(3, int(6 * fs)), cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * fs, (0, 230, 255), max(1, int(2 * fs)), cv2.LINE_AA)
    return img


def stream_look(img, um_per_px, objective_mag, rotate_180=True, adapter=STREAM_ADAPTER):
    """img (H, W, 3) BGR uint8 -> a new picture as Stream saves it: turned 180 deg (rotate_180: as Stream shows this
    camera), its magnification label and scale bar, nothing else.  um_per_px: of img as given (the rotation keeps it)."""
    from PIL import Image, ImageDraw
    im = np.ascontiguousarray(img[::-1, ::-1] if rotate_180 else img).copy()
    H, W = im.shape[:2]
    s = W / 1920.0
    um, L = bar_length(um_per_px, BAR_PX * s)
    L = int(round(L))
    # the box: Stream's 180 x 28 (black edge included) at 1920, 10 px from the edges, wide enough for the bracket
    bw, bh, m = max(int(round(180 * s)), L + int(round(10 * s))), max(14, int(round(28 * s))), int(round(10 * s))
    x1, y1 = W - m, H - m
    x0, y0 = x1 - bw + 2, y1 - bh + 1
    sh = max(1, int(round(4 * s)))                      # (its drop shadow, down and to the right)
    reg = im[y0 + sh:min(H, y1 + sh + 1), x0 + sh:min(W, x1 + sh + 1)]
    reg[:] = (reg.astype(np.float32) * 0.55).astype(np.uint8)
    pil = Image.fromarray(im[..., ::-1])
    dr = ImageDraw.Draw(pil)
    dr.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(0, 0, 0), width=1)
    t = max(1, int(round(2 * s)))                       # (the bracket: a 2 px line with 2 px ticks 3 px down)
    bx0 = x0 + (bw - L) // 2 - t // 2
    bx1 = bx0 + L + t - 1
    by = y0 + max(3, int(round(3 * s)))
    dr.rectangle([bx0, by, bx1, by + t - 1], fill=(0, 0, 0))
    tk = by + t + max(2, int(round(3 * s)))
    dr.rectangle([bx0, by, bx0 + t - 1, tk], fill=(0, 0, 0))
    dr.rectangle([bx1 - t + 1, by, bx1, tk], fill=(0, 0, 0))
    txt = f"{um:g} \u00b5m"
    f = _font(("segoeui.ttf", "arial.ttf"), max(8, int(round(14 * s))))
    tb = dr.textbbox((0, 0), txt, font=f)
    tx = x0 + (bw - (tb[2] - tb[0])) / 2 - tb[0]
    ty = y1 - max(3, int(round(6 * s))) - tb[3]
    dr.text((tx, ty), txt, fill=(30, 30, 30), font=f)
    mag = f"Magnification:  {objective_mag * adapter:g} x"
    fb = _font(("segoeuib.ttf", "arialbd.ttf"), max(8, int(round(13 * s))))
    lb = dr.textbbox((0, 0), mag, font=fb)
    dr.text((int(round(7 * s)) - lb[0], H - 1 - int(round(7 * s)) - lb[3]), mag, fill=(255, 255, 0), font=fb,
            stroke_width=1, stroke_fill=(40, 40, 0))
    return np.asarray(pil)[..., ::-1].copy()
