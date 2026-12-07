"""Few-layer NiPS3 in one high-magnification tile (50x on the glovebox BX53M): contrast against the local substrate,
regions of 1-4 layers from the green contrast steps (profiles/nips3_layers.json), one record per connected region.

A tile's raw RGGB mosaic (R at (0, 0)) is binned 2 x 2 to linear RGB (0.23 um pixels at 50x: still finer than the
optics resolve), the black level taken off and divided by the flat field (built from the scan's own tiles: see
build_flat).  The substrate is a plane per channel fitted to the pixels that are not material (twice: the second
time without everything the first fit shows as a flake); contrast C = I / substrate - 1, smoothed by 0.8 px.

Layers: each pixel the nearest of 0, 1L .. 4L green contrasts; more negative than 4L by half a step = thicker;
brighter than the substrate or strongly coloured in red / blue = other material (thick flakes, residue).  Each layer's
pixels are opened by a 5 x 5 disc (~1 um): the blurred edge of a thick flake passes through every thin contrast in a
ring 1-3 px wide, and the opening removes such rings while a 3 um monolayer (13 px) stays.  Then each terrace is
measured hole-filled and the narrow ones, and 1L ones that are mottled or ragged (residue), are dropped: terraces().
A candidate is a connected region of 1-4 layers of at least min_area_um2; its smallest layer number with at least
min_layer_um2 is its layer ("1L?" - l1 "maybe" - when its 1L terraces are all under SURE_1L_WIDTH_UM wide).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

PROFILE = Path(__file__).resolve().parents[1] / "profiles" / "nips3_layers.json"
LAYER_BGR = {1: (0, 255, 255), 2: (0, 255, 0), 3: (255, 255, 0), 4: (0, 140, 255)}   # outlines (BGR): 1L yellow, 2L green, 3L cyan, 4L orange
THUMB_DIV = 8                   # thumbnails for the chip map: 1/8 of the half-res frame
OPEN_PX = 3                     # opening disc (half-res px, ~0.7 um at 50x): planted-patch test on real tiles, 2026-11-23:
                                # 2 um discs found 10/10 (1L), 9/10 (2L), 7/10 (3L); with 5 px 6/10, 0/10, 0/10
MIN_PIECE_UM2 = 1.5             # a region needs one connected terrace this large: drops clusters of sub-um specks (the
                                # grouping joins them) and keeps 2 um patches (~2 um2 measured after the blur)
EDGE_PX = 3                     # a region this close to the tile border is cut by it
# Terraces (2026-12-03, chip 20261203_2: 580 regions read 1L, none a monolayer at 100x).  Each pixel is classified
# alone, so noise leaves pinholes in a real terrace: they are filled (3 x 3 closing) before its width is measured.  A
# terrace's width is the widest disc inside it (hole-filled).  The blurred rim of a thicker flake, the gaps between
# thick flakes and narrow thicker slivers read 1L at 50x and are 1.5-2.5 um wide; the user's reference monolayer is
# 3.0 um wide and 90 % of its pixels are 1L-coloured, while residue haze and streaks are mottled (63-75 %).
FILL_PX = 3
MIN_WIDTH_UM = {1: 1.8, 2: 1.5, 3: 1.5, 4: 1.5}    # narrower terraces are rims and slivers, not counted
SURE_1L_WIDTH_UM = 2.8          # a 1L terrace at least this wide is "1L"; 1.8-2.8 um is "1L?" (check at 100x)
MIN_1L_DENSITY = 0.8            # share of 1L-coloured pixels in a 1L terrace (hole-filled): below it, residue
MIN_1L_SOLIDITY = 0.8           # its area over its convex hull's: residue haze is ragged (0.54-0.78 on 20261203_2), the
                                # reference monolayer 0.95, and a chip whose colours sit off the calibration reads its
                                # 1L as mottled, so the density alone (nearest class) does not reject the haze


def load_calibration(path=None):
    d = json.loads(Path(path or PROFILE).read_text(encoding="utf-8"))
    d["green"] = [float(v) for v in d["green"]]
    d["red"] = [float(v) for v in d.get("red") or []]
    return d


def read_raw(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise RuntimeError(f"could not read {path}")
    return a


def half_rgb(a, dark=0.0):
    """(H/2, W/2, 3) float32 linear RGB, black level off: a raw RGGB mosaic binned 2 x 2, or an RGB picture halved."""
    if a.ndim == 2:
        f = a.astype(np.float32)
        h, w = (f.shape[0] // 2) * 2, (f.shape[1] // 2) * 2
        f = f[:h, :w]
        return np.dstack([f[0::2, 0::2], 0.5 * (f[0::2, 1::2] + f[1::2, 0::2]), f[1::2, 1::2]]) - float(dark)
    rgb = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32)
    return cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA) - float(dark)


# ------------------------------------------------------------------------------------------------ flat field
def coarse(I, k=8):
    """The large-scale picture (two 5 x 5 medians on an 8x smaller copy: ~70 half-res px, ~15 um at 50x): what the
    illumination and the substrate do, without the small features.  (OpenCV's float median: 3 or 5 only.)"""
    h, w = I.shape[:2]
    small = np.ascontiguousarray(cv2.resize(I, (max(w // k, 8), max(h // k, 8)), interpolation=cv2.INTER_AREA), np.float32)
    small = cv2.medianBlur(cv2.medianBlur(small, 5), 5)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _off(q, tol):
    """q: (h, w, 3) relative deviation (smoothed).  Pixels off by more than tol, or 4 noise widths, in any channel."""
    bad = np.zeros(q.shape[:2], bool)
    for c in range(3):
        v = q[..., c]
        sm = v[::5, ::5]
        sd = 1.4826 * float(np.median(np.abs(sm - np.median(sm))))
        bad |= np.abs(v) > max(tol, 4.0 * sd)
    return bad


def material_mask(I, tol=0.03):
    """Pixels that differ from the large-scale picture by more than tol (or 4 noise widths) in any channel, after a
    1.5 px smoothing (a raw red pixel alone is ~6 % noisy), dilated: flakes, dust."""
    q = cv2.GaussianBlur(I, (0, 0), 1.5) / np.maximum(coarse(I), 1e-3) - 1.0
    bad = _off(q, tol).astype(np.uint8)
    return cv2.dilate(bad, np.ones((9, 9), np.uint8)).astype(bool)


def flat_frame(I, tol=0.03):
    """One tile's share of the flat field: (I divided by its substrate median per channel, the illumination kept, as
    float16; the material mask: off the large-scale picture by more than tol)."""
    bad = material_mask(I, tol)
    med = np.median(I[~bad][::7], axis=0) if (~bad).sum() > 1000 else np.median(I.reshape(-1, 3)[::7], axis=0)
    return (I / np.maximum(med, 1e-3)).astype(np.float16), bad, med.astype(np.float32)


def build_flat(frames, smooth=1.5):
    """Flat field (h, w, 3), median 1, from flat_frame()s of many tiles: per pixel the median of the tiles where it
    is not material (flakes move between tiles; the illumination does not).  Where it is "material" in most tiles
    (fewer than a quarter left) it is on the optics (dirt, which stays put): the median of all tiles there."""
    import warnings
    N = len(frames)
    nok = np.zeros(frames[0][1].shape, np.int32)
    for _, b, *_r in frames:
        nok += ~b
    keep_all = nok < max(3, N // 4)
    out = []
    for c in range(3):
        st = np.stack([f[..., c].astype(np.float32) for f, *_r in frames])
        m_all = np.median(st, axis=0)
        for k, (_, b, *_r) in enumerate(frames):
            st[k][b] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmedian(st, axis=0)
        del st
        m = np.where(keep_all | ~np.isfinite(m), m_all, m).astype(np.float32)
        if smooth > 0:
            m = cv2.GaussianBlur(m, (0, 0), smooth)
        out.append(m / float(np.median(m)))
    return np.dstack(out).astype(np.float32)


def flat_from_npz(path, shape):
    """A flat field of the scan program (flakeid.mm.FlatField .npz, full resolution) at this module's half size."""
    z = np.load(path)
    f = z["flat"].astype(np.float32)
    f = cv2.resize(f, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return f / np.median(f.reshape(-1, 3), axis=0)


# ------------------------------------------------------------------------------------------------ one tile
def _plane(I, ok, step=6):
    """Per channel a quadratic surface fitted to I where ok (subsampled, robust): (h, w, 3), or None if too few points.
    (Quadratic: what the flat field leaves of the vignetting, and an oxide gradient.)"""
    h, w = I.shape[:2]
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    m = ok[ys, xs]
    if m.sum() < 200:
        return None
    x, y = xs[m] / w - 0.5, ys[m] / h - 0.5
    A = np.c_[np.ones_like(x), x, y, x * x, x * y, y * y]
    hs, ws = max(h // 8, 4), max(w // 8, 4)                 # (evaluated on an 8x coarser grid, interpolated up)
    Y, X = np.mgrid[0:hs, 0:ws].astype(np.float32)
    X, Y = (X + 0.5) / ws - 0.5, (Y + 0.5) / hs - 0.5
    out = np.empty((hs, ws, 3), np.float32)
    for c in range(3):
        v = I[ys, xs, c][m].astype(np.float64)
        coef = np.linalg.lstsq(A, v, rcond=None)[0]
        r = v - A @ coef
        mad = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        k = np.abs(r) < 3 * mad
        if k.sum() > 100:
            coef = np.linalg.lstsq(A[k], v[k], rcond=None)[0]
        a = coef.astype(np.float32)
        out[..., c] = a[0] + a[1] * X + a[2] * Y + a[3] * X * X + a[4] * X * Y + a[5] * Y * Y
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


def contrast(I, ref=None):
    """(C, substrate share, B): C = I / substrate - 1 per channel.  ref (3,): the piece's substrate level (flat-field
    corrected): the tile's substrate is the pixels within 5 % of it, the level scaled to them (lamp drift), and a
    quadratic surface only when they cover 30 % of the tile and it stays within 3 % of the level.  A tile filled by a
    large flake otherwise fits its substrate to the flake (20261123_run_1: thick flakes read as 1L, and smooth ramps
    of a few % near them as large thin regions).  Without ref: fitted on the tile alone."""
    if ref is not None:
        ref = np.asarray(ref, np.float32)
        Is = cv2.GaussianBlur(I, (0, 0), 1.5)
        near = (np.abs(Is / ref - 1.0) < 0.05).all(axis=2)
        Bc = ref.copy()
        if near.mean() >= 0.05:
            Bc = (ref * np.median(I[near][::3] / ref, axis=0)).astype(np.float32)
        ok = ~cv2.dilate(_off(Is / Bc - 1.0, 0.025).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        B = np.broadcast_to(Bc, I.shape).astype(np.float32)
        if ok.mean() >= 0.3:
            okd = cv2.erode(ok.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            B2 = _plane(I, okd if okd.sum() > 2000 else ok)
            if B2 is not None and (np.abs(np.percentile(B2.reshape(-1, 3)[::50], [2, 98], axis=0) / Bc - 1.0) < 0.03).all():
                B = B2
        C = I / np.maximum(B, 1e-3) - 1.0
        return C.astype(np.float32), float(ok.mean()), B
    med = np.median(I.reshape(-1, 3)[::5], axis=0)
    ok = ~material_mask(I, 0.03)
    B = None
    for _ in range(2):
        okd = cv2.erode(ok.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        B2 = _plane(I, okd if okd.sum() > 2000 else ok)
        if B2 is None:
            break
        B = B2
        C = cv2.GaussianBlur(I, (0, 0), 1.5) / np.maximum(B, 1e-3) - 1.0
        ok = ~cv2.dilate(_off(C, 0.025).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if B is None:
        B = np.broadcast_to(med, I.shape).astype(np.float32)
    C = I / np.maximum(B, 1e-3) - 1.0
    return C.astype(np.float32), float(ok.mean()), B


def sharpness(G):
    """Focus measure of a tile: the steepest green gradients (99.5th percentile, per pixel) over the tile's green range
    (99.5th - 0.5th percentile), i.e. about 1 / the width of its sharpest edges in pixels.  Independent of how much is
    on the tile and of the edges' height: a tile with one crisp chip edge or nothing but substrate is not taken for a
    blurred one (20261123_run_2: the chip-edge row was), while defocus widens every edge and lowers it."""
    g = cv2.GaussianBlur(G, (0, 0), 0.7)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gm = np.sqrt(gx * gx + gy * gy)[::2, ::2]
    lo, hi = np.percentile(g[::4, ::4], [0.5, 99.5])
    return float(np.percentile(gm, 99.5) / max(float(hi - lo), 1.0))

def layer_vectors(cal):
    """(n, 3) contrast vector of each layer number 1..n: the calibration's "rgb", else its green steps only."""
    if cal.get("rgb"):
        return np.asarray(cal["rgb"], np.float32)
    return None


def layer_map(C, cal, with_near=False):
    """Per pixel: 0 substrate, 1..n layers, 5 thicker, 6 other (bright / coloured).  With an "rgb" calibration: the
    nearest of 0 and the layers' contrast vectors (euclidean) within "tol"; none within it: other material (5).
    with_near: also the nearest class within twice "tol" (5 beyond): a chip whose colours sit a little off the
    calibration still reads its layers there (the 1L density test)."""
    V = layer_vectors(cal)
    if V is not None:
        Cs = cv2.GaussianBlur(C, (0, 0), 0.8)
        L = np.vstack([np.zeros((1, 3), np.float32), V])
        d = np.sqrt(((Cs[..., None, :] - L[None, None]) ** 2).sum(axis=3))
        lab = d.argmin(axis=2).astype(np.uint8)
        dm = d.min(axis=2)
        near = lab.copy()
        near[dm > 2 * float(cal.get("tol", 0.07))] = 5
        lab[dm > float(cal.get("tol", 0.07))] = 5
        return (lab, Cs, near) if with_near else (lab, Cs)
    g = cal["green"]
    lev = np.array([0.0] + g, np.float32)
    Cs = cv2.GaussianBlur(C, (0, 0), 0.8)
    G = Cs[..., 1]
    lab = np.argmin(np.abs(G[..., None] - lev[None, None, :]), axis=2).astype(np.uint8)
    step4 = abs(g[3] - g[2]) if len(g) >= 4 else abs(g[0])
    lab[G < g[-1] - 0.5 * step4] = 5
    pos = max(0.5 * abs(g[0]), float(cal.get("min_tol", 0.02)) * 2)
    other = (G > pos) | (np.abs(Cs[..., 0]) > 0.15) | (np.abs(Cs[..., 2]) > 0.15)
    lab[other & (lab <= 4)] = 6
    return (lab, Cs, lab) if with_near else (lab, Cs)


def render(I, B, wb, enhance=0.0):
    """uint8 BGR picture of a half-res crop: true colour (white balance wb, median substrate green at 0.204 linear,
    gamma 1/2.2), or enhance > 0: contrast to the substrate stretched (grey substrate, 0.5 + enhance * C)."""
    if enhance > 0:
        C = cv2.GaussianBlur(I, (0, 0), 0.8) / np.maximum(B, 1e-3) - 1.0          # (smoothed as the analysis sees it)
        v = np.clip(0.55 + enhance * C, 0, 1)
    else:
        k = 0.204 / max(float(np.median(B[..., 1])) * float(wb[1]), 1e-3)
        v = np.clip(I * np.asarray(wb, np.float32) * k, 0, 1) ** (1 / 2.2)
    return cv2.cvtColor((v * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)



def _srgb_enc(v):
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)


def stream_view(I, B, ccm, smooth=0.7):
    """uint8 BGR picture in Olympus Stream's look: [I/B 1] @ ccm (4 x 3) as linear sRGB (profiles/nips3_layers.json
    stream_matrix_4x3, fitted on a Stream picture of the same camera), lightly smoothed (Stream's pictures are
    denoised; a raw frame alone looks grainier)."""
    X = (cv2.GaussianBlur(I, (0, 0), smooth) if smooth > 0 else I) / np.maximum(B, 1e-3)
    M = np.asarray(ccm, np.float32)
    lin = X.reshape(-1, 3) @ M[:3] + M[3]
    out = (_srgb_enc(lin).reshape(I.shape) * 255 + 0.5).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def as_stream(img, cal):
    """Turned as Stream shows the camera picture (stream_rotate_180)."""
    return cv2.rotate(img, cv2.ROTATE_180) if cal.get("stream_rotate_180") else img


def scale_bar(img, um, px_um, label=True):
    """A white scale bar of um micrometres at the bottom right (px_um: um per pixel of img)."""
    L = int(round(um / px_um))
    h, w = img.shape[:2]
    x1, y = w - 12, h - 14
    cv2.line(img, (x1 - L, y), (x1, y), (255, 255, 255), 3)
    if label:
        cv2.putText(img, f"{um:g} um", (x1 - L, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img

def terraces(lab, px_um, open_px=OPEN_PX, filt=True, near=None):
    """{k: mask of layer k's terraces} for k 1-4, and the 1L terraces' (width um, sure) per pixel label: pinholes
    filled, opened by open_px, then (filt) terraces narrower than MIN_WIDTH_UM dropped, and 1L terraces less dense than
    MIN_1L_DENSITY (near: layer_map's nearest class, for the density; else lab).  Returns (layers, w1 (float map: each kept 1L terrace's width on its pixels, 0 elsewhere))."""
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
    layers = {}
    w1 = np.zeros(lab.shape, np.float32)
    for k in range(1, 5):
        raw = lab == k
        m = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((FILL_PX, FILL_PX), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ko)
        if not filt or not m.any():
            layers[k] = m
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        keep = np.zeros(n, bool)
        width = np.zeros(n, np.float32)
        for i in range(1, n):
            x0, y0, bw, bh = (int(v) for v in st[i, :4])
            sl = (slice(y0, y0 + bh), slice(x0, x0 + bw))
            f = (cc[sl] == i).astype(np.uint8)
            cs, _ = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(f, cs, -1, 1, -1)                  # (holes filled: thicker specks inside a terrace)
            w = float(cv2.distanceTransform(np.pad(f, 1), cv2.DIST_L2, 5).max() * 2 * px_um)
            if w < MIN_WIDTH_UM[k]:
                continue
            if k == 1 and float(((near if near is not None else lab)[sl][f.astype(bool)] == 1).mean()) < MIN_1L_DENSITY:
                continue
            if k == 1 and cs:
                hull = cv2.contourArea(cv2.convexHull(np.vstack(cs)))
                if hull > 0 and float(f.sum()) / hull < MIN_1L_SOLIDITY:
                    continue
            keep[i], width[i] = True, w
        layers[k] = keep[cc].astype(np.uint8)
        if k == 1:
            w1 = np.where(keep[cc], width[cc], 0.0).astype(np.float32)
    return layers, w1


def analyse_tile(path, label, stage_xy, M, flat, cal, crops_dir=None, dark=0.0, wb=(1.0, 1.0, 1.0),
                 min_area_um2=0.8, min_layer_um2=0.8, crop_min_um=16.0, ref=None, min_edge=0.3, min_piece_um2=None,
                 filt=True):
    """One tile -> dict(label, sharp, noise, substrate, n, candidates=[...]).  stage_xy: where the stage was (the
    tile's own objective); M: its pixel -> stage matrix (full-resolution pixels).  Crops (enhanced, with layer
    outlines) are written to crops_dir as <label>_<k>.jpg."""
    a = read_raw(path)
    H, W = a.shape[:2]
    I = half_rgb(a, dark)
    if flat is not None and flat.shape[:2] == I.shape[:2]:
        I = I / flat
    C, sub, B = contrast(I, ref)
    lab, Cs, near = layer_map(C, cal, with_near=True)
    M = np.asarray(M, float)
    px_um = math.sqrt(abs(np.linalg.det(M))) * 2.0            # (half-res pixels)
    a_px = px_um * px_um
    V = layer_vectors(cal)
    g = cal.get("green") or [-0.09]
    subst = lab == 0
    sig = float(1.4826 * np.median(np.abs(Cs[..., 1][subst] - np.median(Cs[..., 1][subst])))) if subst.any() else float("nan")
    layers, w1 = terraces(lab, px_um, filt=filt, near=near)
    thin = np.zeros(lab.shape, np.uint8)
    for k in range(1, 5):
        thin |= layers[k]
    thin = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    thick = ((lab == 5) | (lab == 6)).astype(np.uint8)
    thick_near = cv2.dilate(thick, np.ones((9, 9), np.uint8)).astype(bool)
    # (one region per flake: terraces of 1-4 layers that touch across the 1-3 px border between them are grouped;
    # their areas are measured on the terraces themselves)
    grp = cv2.dilate(thin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, cc, st, cen = cv2.connectedComponentsWithStats(grp, connectivity=8)
    thin_b = thin.astype(bool)
    gx = cv2.Sobel(Cs, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(Cs, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gg = (gx * gx + gy * gy) if V is not None else (gx * gx + gy * gy)[..., 1:2]
    grad = cv2.dilate(np.sqrt(gg.sum(axis=2)), np.ones((5, 5), np.uint8))     # (the steepest within 2 px: a 4L mask ends near the top of its step)
    n_diffuse = 0
    h, w = lab.shape
    out = []
    for i in range(1, n):
        x0, y0, bw, bh, _ = (int(v) for v in st[i])
        area = int(((cc[y0:y0 + bh, x0:x0 + bw] == i) & thin_b[y0:y0 + bh, x0:x0 + bw]).sum())
        if area * a_px < min_area_um2:
            continue
        sl = (slice(y0, y0 + bh), slice(x0, x0 + bw))
        m = (cc[sl] == i) & thin_b[sl]
        areas = {k: float((layers[k][sl].astype(bool) & m).sum() * a_px) for k in range(1, 5)}
        have = [k for k in range(1, 5) if areas[k] >= min_layer_um2]
        if not have:
            continue
        # its 1L: "sure" when a 1L terrace is SURE_1L_WIDTH_UM wide, "maybe" when only narrower ones; a region whose
        # 1L is only "maybe" and that has thicker layers is labelled by them (a 1L-coloured edge of a 2L / 3L flake)
        w1L = float(w1[sl][m].max()) if 1 in have else 0.0
        l1 = None if 1 not in have else ("sure" if (w1L >= SURE_1L_WIDTH_UM or not filt) else "maybe")
        kmin = have[1] if (l1 == "maybe" and len(have) > 1) else have[0]
        kdom = max(have, key=lambda k: areas[k])
        # edge sharpness: a flake ends in a step (~0.5 um), a halo or a brightness ramp fades over many um.  The green
        # gradient on the region's border where it meets the substrate (not where it touches thick material), times
        # 2 px, over the contrast of its thinnest layer: ~0.7 for a flake at the optics' resolution, ~0.1 for a ramp
        bnd = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~thick_near[sl]
        esharp = None
        if bnd.sum() >= 8:
            mk0 = layers[kmin][sl].astype(bool) & m
            if V is not None:            # (the size of the step: the region's contrast vector)
                cmin = float(np.linalg.norm(np.median(Cs[sl][mk0], axis=0))) if mk0.any() else float(np.linalg.norm(V[kmin - 1]))
            else:
                cmin = abs(float(np.median(Cs[..., 1][sl][mk0]))) if mk0.any() else abs(g[0])
            esharp = float(np.median(grad[sl][bnd])) * 2.0 / max(cmin, 0.01)
            if esharp < min_edge:
                n_diffuse += 1
                continue
        mk = layers[kmin][sl].astype(bool) & m
        dist = cv2.distanceTransform(np.pad(mk.astype(np.uint8), 1), cv2.DIST_L2, 5)
        diam = float(dist.max() * 2 * px_um)
        # (the largest connected terrace of the region: a flake has one; scattered specks grouped together do not)
        piece = 0.0
        terr = {k: 0.0 for k in range(1, 5)}           # (each layer's largest connected terrace: the 100x targets' layer range)
        for k in have:
            nn, _, st2, _ = cv2.connectedComponentsWithStats((layers[k][sl].astype(bool) & m).astype(np.uint8), connectivity=8)
            if nn > 1:
                terr[k] = float(st2[1:, 4].max()) * a_px
                piece = max(piece, terr[k])
        wide = max(float(cv2.distanceTransform(np.pad((layers[k][sl].astype(bool) & m).astype(np.uint8), 1),
                                               cv2.DIST_L2, 5).max() * 2 * px_um) for k in have)
        if piece < (MIN_PIECE_UM2 if min_piece_um2 is None else min_piece_um2):
            continue
        cg = float(np.median(Cs[..., 1][sl][m]))
        cr = float(np.median(Cs[..., 0][sl][m]))
        cb = float(np.median(Cs[..., 2][sl][m]))
        per = {}
        for k in have:
            mm = layers[k][sl].astype(bool) & m
            per[k] = [float(np.median(Cs[..., c][sl][mm])) for c in range(3)]
        mdom = per[kdom]
        if V is not None:
            colour_ok = bool(np.linalg.norm(np.asarray(mdom) - V[kdom - 1]) <= float(cal.get("tol", 0.07)))
        else:
            rexp = cal["red"][kdom - 1] if len(cal.get("red") or []) >= kdom else None
            colour_ok = None if rexp is None else bool(abs(mdom[0] - rexp) <= float(cal.get("red_tol", 0.05)))
        edge = x0 <= EDGE_PX or y0 <= EDGE_PX or x0 + bw >= w - EDGE_PX or y0 + bh >= h - EDGE_PX
        attached = bool(thick_near[sl][m].any())
        # position: the region's centroid (full-res pixels) -> stage, as the scan's M (stage that centres p = stage + M (p - c))
        yy_, xx_ = np.nonzero(m)
        cen_i = (x0 + float(xx_.mean()), y0 + float(yy_.mean()))
        cx, cy = cen_i[0] * 2 + 0.5, cen_i[1] * 2 + 0.5
        sxy = np.asarray(stage_xy, float) + M @ np.array([cx - W / 2.0, cy - H / 2.0])
        rec = dict(tile=label, k=i, layer=kmin, dominant=kdom, area_um2=round(area * a_px, 2), l1=l1, w1L_um=round(w1L, 2),
                   **{f"a{k}L_um2": round(areas[k], 2) for k in range(1, 5)},
                   **{f"t{k}L_um2": round(terr[k], 2) for k in range(1, 5)},
                   diam_um=round(diam, 2), widest_um=round(wide, 2), piece_um2=round(piece, 2), edge_sharp=None if esharp is None else round(esharp, 3), cg=round(cg, 4), cr=round(cr, 4), cb=round(cb, 4),
                   layer_contrast={str(k): [round(v, 4) for v in per[k]] for k in per},
                   colour_ok=colour_ok, edge=bool(edge), attached=attached, px=[round(cx, 1), round(cy, 1)],
                   x=round(float(sxy[0]), 2), y=round(float(sxy[1]), 2), bbox_um=[round(bw * px_um, 1), round(bh * px_um, 1)])
        if crops_dir is not None:
            half = max(crop_min_um / 2.0, 0.5 * max(bw, bh) * px_um + 5.0) / px_um
            ccx, ccy = cen_i
            X0, X1 = int(max(0, ccx - half)), int(min(w, ccx + half))
            Y0, Y1 = int(max(0, ccy - half)), int(min(h, ccy + half))
            ccm = cal.get("stream_matrix_4x3")
            if ccm:                                      # (Olympus Stream's look; else the contrast stretched)
                col = stream_view(I[Y0:Y1, X0:X1], B[Y0:Y1, X0:X1], ccm)
            else:
                col = render(I[Y0:Y1, X0:X1], B[Y0:Y1, X0:X1], wb, enhance=2.5)
            sc = max(1, int(round(300 / max(col.shape[:2]))))
            col = cv2.resize(col, (col.shape[1] * sc, col.shape[0] * sc), interpolation=cv2.INTER_CUBIC)
            lined = col.copy()
            for k in range(1, 5):
                mk2 = (layers[k][Y0:Y1, X0:X1].astype(bool) & (cc[Y0:Y1, X0:X1] == i)).astype(np.uint8)
                if mk2.any():
                    mk2 = cv2.resize(mk2, (mk2.shape[1] * sc, mk2.shape[0] * sc), interpolation=cv2.INTER_NEAREST)
                    cs, _ = cv2.findContours(mk2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(lined, cs, -1, LAYER_BGR[k], 2)
            col, lined = as_stream(col, cal), as_stream(lined, cal)
            for im in (col, lined):
                scale_bar(im, 5.0, px_um / sc)
            Path(crops_dir).mkdir(parents=True, exist_ok=True)
            base = f"{label}_{i}"
            cv2.imwrite(str(Path(crops_dir) / f"{base}_c.jpg"), col, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(Path(crops_dir) / f"{base}_l.jpg"), lined, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rec["crop"] = base
            rec["tile_pic"] = f"tiles/{label}.jpg"
        out.append(rec)
    if crops_dir is not None and out and cal.get("stream_matrix_4x3"):
        # the whole 50x tile in Stream's look at the analysis' resolution (half size, 0.23 um per pixel: a quarter of
        # the bytes of the full one, which large chips felt), every region outlined by its layers and labelled
        full = stream_view(I, B, cal["stream_matrix_4x3"])
        for rec in out:
            j = rec["k"]
            for k in range(1, 5):
                mk2 = (layers[k].astype(bool) & (cc == j)).astype(np.uint8)
                if mk2.any():
                    cs, _ = cv2.findContours(mk2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(full, cs, -1, LAYER_BGR[k], 1)
        full = as_stream(full, cal)
        H2, W2 = full.shape[:2]
        for rec in out:                                  # (labels after the turn: the centroid turned too)
            px, py = rec["px"][0] / 2.0, rec["px"][1] / 2.0
            if cal.get("stream_rotate_180"):
                px, py = W2 - 1 - px, H2 - 1 - py
            cv2.putText(full, f"{rec['layer']}L", (int(px) + 8, int(py) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        LAYER_BGR[rec["layer"]], 1, cv2.LINE_AA)
        scale_bar(full, 20.0, px_um)
        td = Path(crops_dir).parent / "tiles"
        td.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(td / f"{label}.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if crops_dir is not None:
        # every tile's thumbnail (1/16 of the camera's pixels, ~1.9 um per pixel at 50x), turned as Stream shows it:
        # the chip map is put together from these (__main__.chip_map)
        h, w = I.shape[:2]
        small = cv2.resize(I, (max(w // THUMB_DIV, 1), max(h // THUMB_DIV, 1)), interpolation=cv2.INTER_AREA)
        Bs = cv2.resize(np.ascontiguousarray(B, np.float32), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
        if cal.get("stream_matrix_4x3"):
            th = stream_view(small, Bs, cal["stream_matrix_4x3"], smooth=0)
        else:
            th = render(small, Bs, wb)
        thd = Path(crops_dir).parent / "thumbs"
        thd.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(thd / f"{label}.jpg"), as_stream(th, cal), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dict(label=label, x=float(stage_xy[0]), y=float(stage_xy[1]), sharp=round(sharpness(I[..., 1]), 4),
                noise=round(sig, 5), substrate=round(sub, 3), n=len(out), n_diffuse=n_diffuse, candidates=out)


# ------------------------------------------------------------------------------------------------ worker processes
# (here, not in __main__: Windows starts workers by importing the module that holds these functions)
_W = {}


def pool_init(flat, cal, kw):
    _W.update(flat=flat, cal=cal, kw=kw)


def pool_one(job):
    path, label, xy, M, crops = job
    try:
        return analyse_tile(path, label, xy, M, _W["flat"], _W["cal"], crops_dir=crops, **_W["kw"])
    except Exception as e:
        return dict(label=label, error=f"{type(e).__name__}: {e}", candidates=[], n=0)
