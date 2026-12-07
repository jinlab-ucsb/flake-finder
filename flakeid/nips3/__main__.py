"""python -m flakeid.nips3: few-layer NiPS3 candidates from high-magnification tile scans.

  python -m flakeid.nips3 D:/FlakeScans/20261123_1_tiles -o D:/FlakeScans/results/test      one finished tile folder
  python -m flakeid.nips3 D:/FlakeScans -o <results>/<run> --run 20261123_run_1.json [--follow]
                                                     every NiPS3 piece of a run (--follow: as the scan program writes
                                                     the tiles; ends when the run file says the scans are done)

Per piece, in <out>/<piece>/:
  <piece>_nips3_candidates.csv   one row per region of 1-4 layers (duplicates from overlapping tiles merged), best
                                 first: fewest layers, then the area of that layer; stage positions for the scan's own
                                 objective, the 10x and the 100x
  <piece>_nips3.json             the same and the piece's numbers: noise, focus (blurred tiles), the contrast histogram
  crops/                         <tile>_<k>_c.jpg (colour) and _l.jpg (contrast x2.5 with the layer outlines)
  index.html                     the candidates page (filters, crops, the contrast histogram with the calibration)
  export_done.json               written last (the scan program's per-piece copy to the share waits for it)

The flat field: from the piece's own tiles (the per-pixel median of FLAT_N of them, material masked), or --flat.
The layer calibration: flakeid/profiles/nips3_layers.json (PROVISIONAL until measured), or --cal.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from flakeid.scope.stream_look import mark_flakes, stream_look

from . import detect as D

FLAT_N = 40
PX_10X_UM = 0.585714              # the glovebox 10x pixel (Olympus Stream's; 100x: / 10, 5x: x 2), for the scale bars
FLAT_FILE = "nips3_flat.npz"
SUBSTRATE_LEVEL = 0.21            # the substrate's green, fraction of full scale, as the scan's exposure sets it (raw)     # the piece's flat field and substrate level, beside its tiles
CSV_COLS = ["id", "layer", "l1", "w1L_um", "dominant", "a1L_um2", "a2L_um2", "a3L_um2", "a4L_um2", "area_um2", "diam_um", "cg", "cr", "cb",
            "colour_ok", "attached", "edge", "tile", "x", "y", "x10", "y10", "x100", "y100", "dups", "crop"]
DONE_RUN = ("scans_done", "imaging", "domains", "done", "stopped", "failed", "imaged", "cancelled")
FINAL_RUN = ("done", "stopped", "failed", "cancelled")       # (the 100x pictures taken, or the run over)
TARGET_COLS = ["order", "label", "flake_id", "stage_x_um", "stage_y_um", "z10_um", "thickness_nm", "x10_um", "y10_um",
               "area_1L_um2", "area_2L_um2", "area_3L_um2", "piece_um2", "tile"]
DONE_PIECE = ("scanned", "failed", "imaged", "done")
IDLE_END_S = 1800.0           # following: no new tile and no run-file change for this long -> the scan is gone


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def terrace_in_range(c, lo, hi):
    """(largest connected terrace of the layers lo..hi, um2; the thinnest of those layers with that terrace) of a
    candidate.  Records from before the per-layer terraces (t<k>L_um2): its largest terrace when its thinnest layer is
    in the range."""
    if any(f"t{k}L_um2" in c for k in range(1, 5)):
        best, kb = 0.0, None
        for k in range(lo, hi + 1):
            v = float(c.get(f"t{k}L_um2") or 0)
            if v > best:
                best, kb = v, k
        return best, kb
    return (float(c.get("piece_um2") or 0), c["layer"]) if lo <= c["layer"] <= hi else (0.0, None)


def metadata_xy(mdf):
    """(x, y) stage um of a tile from its metadata.txt alone (its raw frame may be gone), or None."""
    try:
        md = json.loads(Path(mdf).read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    for v in md.values():
        if isinstance(v, dict) and "XPositionUm" in v and "YPositionUm" in v:
            try:
                return float(v["XPositionUm"]), float(v["YPositionUm"])
            except (TypeError, ValueError):
                return None
    return None


GOOD_MIN_UM2 = 15.0     # the page's "Good flakes": a connected 2L / 3L / confident-1L terrace this large (2026-12-03, chip
                        # 20261203_2: keeps all 10 flakes picked by hand from the 100x pictures, plus ~7 thicker regions
                        # and rims of thick flakes the 50x cannot tell apart; at 20 um2 it lost a clean 19 um2 3L)


def best_terrace(c):
    """The largest connected terrace of 2L, 3L or a confident 1L (um2): what makes a flake worth using."""
    t1 = float(c.get("t1L_um2") or 0) if (c.get("l1") == "sure" or c.get("l1") is None and c.get("layer") == 1) else 0.0
    return max(float(c.get("t2L_um2") or 0), float(c.get("t3L_um2") or 0), t1)


def maybe_1l(c):
    """A region labelled 1L whose 1L terraces are all narrower than detect.SURE_1L_WIDTH_UM ("1L?")."""
    return c.get("layer") == 1 and c.get("l1") == "maybe"


def layer_range(a):
    lo, hi = (int(v) for v in (a.layers or (1, 3)))
    lo, hi = max(1, min(4, lo)), max(1, min(4, hi))
    return (lo, hi) if lo <= hi else (hi, lo)


def tile_params(tiles_dir):
    """scan_params.json of a tile folder (scan program): material, oxide, scan_objective {objective, M, offset_um, dark,
    wb_gains}; the piece's _chip.json as a fallback."""
    tiles_dir = Path(tiles_dir)
    for p in (tiles_dir / "scan_params.json",
              tiles_dir.parent / (tiles_dir.name.rsplit("_tiles", 1)[0] + "_chip.json")):
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if d.get("scan_objective"):
            return d
    return {}


def offset_100x():
    """The 100x objective's XY offset from the 10x: the measured objective_offsets of the program folder's
    scan_settings.json (10x -> 100x; the 50x tiles' offset was measured the same way), else FLAKEID_OFFSET_100X (set by
    the scan program for the analysis it starts) or offset_100x_um of the settings, else flakeid.hwconst's."""
    from flakeid.hwconst import OFFSET_100X
    try:
        from flakeid.scope.objoffsets import offset_between
        from flakeid.scope.settings import load
        sf = Path(__file__).resolve().parents[2] / "scan_settings.json"
        if sf.is_file():
            s = load(str(sf))
            d = offset_between(s, "10x", "100x")       # (the objective offsets tool: measured with the 50x the same way)
            if d is not None:
                return (float(d[0]), float(d[1]))
            if not os.environ.get("FLAKEID_OFFSET_100X"):
                return (float(s.offset_100x_um[0]), float(s.offset_100x_um[1]))
    except Exception:
        pass
    return OFFSET_100X


class Piece:
    def __init__(self, name, tiles_dir, out_root, cal, a):
        from flakeid.mm import read_tile  # noqa: F401  (import check early)
        self.name, self.tiles, self.a, self.cal = name, Path(tiles_dir), a, cal
        self.out = Path(out_root) / name
        self.crops = self.out / "crops"
        self.done, self.results, self.flat, self.flat_how = set(), [], None, ""
        self.params = {}
        self.pool = None
        self.finished = False
        self.M, self.obj, self.off, self.dark, self.wb, self.oxide = np.eye(2) * 0.1171, "?", (0.0, 0.0), 128.0, (2.07, 1.0, 1.0), None
        self.root = None                # the run folder (run mode): <name>_targets.csv goes there, <name>_100x/ comes from it
        self.ztile, self.dz = {}, None   # each tile's focus (its objective) and that objective's focus offset from 10x
        self.summ, self.targets, self.pending_100x = None, [], False
        self.raw_dropped = (0, 0)     # (raw frames deleted, bytes freed: --keep-raw)
        self.tile_level = {}           # (metadata file -> its raw green median: which tiles are substrate)

    def load_params(self):
        self.params = tile_params(self.tiles)
        so = self.params.get("scan_objective") or {}
        if so.get("M"):
            self.M = np.asarray(so["M"], float)
            self.obj = so.get("objective", "?")
        else:
            # (a 10x scan or an older folder: the tiles' own M from their chip.json, else the glovebox 10x / 5)
            self.M = np.array([[-0.5857, 0.0], [0.0, -0.5857]]) / 5.0
            self.obj = "50x (assumed)"
            log(f"  WARNING {self.name}: no scan_objective in scan_params.json: 50x pixels assumed (0.117 um)")
        off = so.get("offset_um") or [0.0, 0.0, 0.0]
        self.off = (float(off[0]), float(off[1]))
        dz = off[2] if len(off) > 2 and off[2] is not None else so.get("focus_offset_used_um")
        self.dz = None if dz is None else float(dz)
        self.dark = float(so.get("dark", 128.0))
        self.wb = tuple(so.get("wb_gains") or (2.07, 1.0, 1.0))
        self.oxide = self.params.get("oxide_nm")

    def metadata_files(self):
        return sorted(self.tiles.glob("*/metadata.txt")) if self.tiles.is_dir() else []

    def make_flat(self, mdfs, complete):
        if self.a.flat:
            return True
        saved = self.tiles / FLAT_FILE
        if saved.is_file():
            # (made by the first analysis of these tiles and kept beside them: a re-analysis after --keep-raw has too
            # few raw tiles left to make it again)
            try:
                z = np.load(saved)
                self.flat, self.ref = z["flat"].astype(np.float32), [float(v) for v in z["ref"]]
                self.flat_how = f"saved with the tiles ({FLAT_FILE})"
                log(f"  {self.name}: flat field {self.flat_how}")
                return True
            except (OSError, ValueError, KeyError) as e:
                log(f"  WARNING {self.name}: {saved} not read ({e}); made again")
        mdfs = [m for m in mdfs if any(m.parent.glob("*.tif"))]          # (tiles whose raw frame is still there)
        from flakeid.mm import read_tile
        # only tiles at the substrate's brightness: the scan set its exposure for the substrate's green at
        # substrate_level of full scale; tiles off the chip, on tape or on its edge are darker (20261203_run_1: its
        # first 40 tiles read green ~150 and ~440 against ~975 on the chip, the flat and substrate level made from them
        # rejected every region of the chip)
        expected = float((self.params.get("scan_objective") or {}).get("substrate_level") or SUBSTRATE_LEVEL) * 4095.0
        lv = self.tile_level
        for m in mdfs:
            if m in lv:
                continue
            t = read_tile(m)
            if t is None:
                continue
            try:
                a = D.read_raw(t.path)
                lv[m] = float(np.median(a[0:1440:8, 1:1920:8]))       # (green sites)
            except Exception:
                continue
        ok = [m for m in mdfs if m in lv and 0.7 * expected <= lv[m] <= 1.3 * expected]
        if len(ok) < FLAT_N and not complete:
            return False
        if len(ok) < 8:
            log(f"  WARNING {self.name}: only {len(ok)} tiles at the substrate's brightness (green ~{expected:.0f}); "
                "the flat field from the tiles nearest to it")
            ok = sorted((m for m in mdfs if m in lv), key=lambda m: abs(lv[m] - expected))[:FLAT_N]
        else:
            log(f"  {self.name}: {len(ok)} of {len(mdfs)} tiles at the substrate's brightness (green {0.7 * expected:.0f}-"
                f"{1.3 * expected:.0f}) for the flat field")
        mdfs = ok
        pick = mdfs if len(mdfs) <= FLAT_N else [mdfs[int(round(i))] for i in np.linspace(0, len(mdfs) - 1, FLAT_N)]
        frames = []
        for m in pick:
            t = read_tile(m)
            if t is None:
                continue
            frames.append(D.flat_frame(D.half_rgb(D.read_raw(t.path), self.dark)))
        if len(frames) >= 8:
            self.flat = D.build_flat(frames)
            self.ref = [float(v) for v in np.median(np.array([f[2] for f in frames]), axis=0)]
            log(f"  {self.name}: substrate level R {self.ref[0]:.0f}, G {self.ref[1]:.0f}, B {self.ref[2]:.0f} counts "
                "(median of the flat-field tiles)")
            self.flat_how = f"from {len(frames)} of the piece's own tiles"
            try:                                         # (kept with the tiles for a later re-analysis)
                np.savez_compressed(self.tiles / FLAT_FILE, flat=self.flat.astype(np.float16), ref=np.asarray(self.ref, np.float32))
            except OSError as e:
                log(f"  WARNING {self.name}: flat field not saved with the tiles ({e})")
        else:
            self.flat = None
            self.flat_how = f"none (only {len(frames)} tiles)"
        log(f"  {self.name}: flat field {self.flat_how}")
        return True

    def step(self, complete):
        """Process the tiles written since the last call.  True if anything was done."""
        if self.finished:
            return False
        mdfs = self.metadata_files()
        if not self.params:
            if not mdfs:
                if complete:
                    log(f"  {self.name}: no tiles in {self.tiles}")
                    self.finish()
                return complete
            self.load_params()
            if self.a.flat:
                t0 = D.read_raw(next(self.tiles.glob("*/*.tif")))
                self.flat = D.flat_from_npz(self.a.flat, D.half_rgb(t0).shape)
                self.flat_how = f"--flat {self.a.flat}"
            log(f"==== {self.name}: {self.obj} tiles in {self.tiles}, {abs(np.linalg.det(self.M)) ** 0.5:.4f} um per pixel")
        if self.flat is None and not self.flat_how:
            if not self.make_flat(mdfs, complete):
                return False
        from flakeid.mm import read_tile
        todo = []
        noraw = 0
        for m in mdfs:
            lbl = m.parent.name
            if lbl in self.done:
                continue
            t = read_tile(m)
            if t is None:
                # (a re-analysis after --keep-raw: the tile's raw frame was deleted - nothing was found on it.  Its
                # position is kept for the chip map, which uses its thumbnail if the results folder has it)
                xy = metadata_xy(m)
                if xy is not None:
                    self.done.add(lbl)
                    self.results.append(dict(label=lbl, x=xy[0], y=xy[1], n=0, candidates=[], noraw=True))
                    noraw += 1
                continue
            todo.append((str(t.path), lbl, [float(v) for v in t.stage_xy], self.M.tolist(), str(self.crops)))
            if t.z_um is not None:
                self.ztile[lbl] = float(t.z_um)
        if noraw:
            log(f"  {self.name}: {noraw} tiles without their raw frame (deleted by --keep-raw): not analysed again")
        if not todo:
            if complete:
                self.finish()
                return True
            return bool(noraw)
        kw = dict(dark=self.dark, wb=self.wb, min_area_um2=self.a.min_area, min_layer_um2=self.a.min_area,
                  ref=getattr(self, "ref", None), min_edge=self.a.min_edge, filt=not getattr(self.a, "no_filter", False))
        if self.a.workers > 1:
            if self.pool is None:
                from concurrent.futures import ProcessPoolExecutor
                self.pool = ProcessPoolExecutor(self.a.workers, initializer=D.pool_init, initargs=(self.flat, self.cal, kw))
            try:
                res = list(self.pool.map(D.pool_one, todo, chunksize=4, timeout=600))
            except Exception as e:              # (a broken pool: on in this process, one tile at a time)
                log(f"  WARNING {self.name}: worker processes failed ({type(e).__name__}: {e}); going on with one")
                try:
                    self.pool.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
                self.pool, self.a.workers = None, 1
                D.pool_init(self.flat, self.cal, kw)
                res = [D.pool_one(j) for j in todo]
        else:
            D.pool_init(self.flat, self.cal, kw)
            res = [D.pool_one(j) for j in todo]
        for j, r in zip(todo, res):
            self.done.add(j[1])
            self.results.append(r)
            if r.get("error"):
                log(f"  ERROR {self.name} tile {j[1]}: {r['error']}")
            elif r.get("n", 0) == 0 and str(getattr(self.a, "keep_raw", "all")) == "candidates":
                # (--keep-raw candidates: a tile with nothing reported loses its raw frame at once - the flat field is
                # made and saved already - so a large chip never needs the space of all its raw frames)
                self.drop_raw(j[1])
        n = len(self.done)
        nc = sum(r.get("n", 0) for r in self.results)
        log(f"  {self.name}: {n} tiles analysed, {nc} regions so far")
        if complete and len(self.done) >= len(mdfs):
            self.finish()
        return True

    def finish(self):
        if self.finished:
            return
        self.finished = True
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None
        OFFSET_100X = offset_100x()
        R = [r for r in self.results if not r.get("error")]
        cands = []
        for r in R:
            for c in r["candidates"]:
                c = dict(c)
                c["x10"], c["y10"] = round(c["x"] - self.off[0], 2), round(c["y"] - self.off[1], 2)
                c["x100"], c["y100"] = round(c["x10"] + OFFSET_100X[0], 2), round(c["y10"] + OFFSET_100X[1], 2)
                cands.append(c)
        # duplicates (the same region in overlapping tiles): the whole one (not at a tile edge), then the larger
        # (a duplicate: another tile's region whose footprint overlaps this one's, bounding boxes in stage um with
        # intersection / union >= 0.3, or both small and within 2 um.  Centres alone are not enough: a small region
        # beside a large flake cut by the tile border was taken for it and the flake dropped, 20261123_run_1)
        def box(c):
            w, h = (c.get("bbox_um") or [0.0, 0.0])
            return c["x10"] - w / 2, c["x10"] + w / 2, c["y10"] - h / 2, c["y10"] + h / 2

        def same(a, b):
            if a["tile"] == b["tile"]:
                return False
            A, B = box(a), box(b)
            iw = max(0.0, min(A[1], B[1]) - max(A[0], B[0]))
            ih = max(0.0, min(A[3], B[3]) - max(A[2], B[2]))
            inter = iw * ih
            union = (A[1] - A[0]) * (A[3] - A[2]) + (B[1] - B[0]) * (B[3] - B[2]) - inter
            if union > 0 and inter / union >= 0.3:
                return True
            return max(a["area_um2"], b["area_um2"]) < 6.0 and abs(a["x10"] - b["x10"]) < 2.0 and abs(a["y10"] - b["y10"]) < 2.0
        cands.sort(key=lambda c: (c["edge"], -c["area_um2"]))
        kept = []
        for c in cands:
            dup = next((k for k in kept if same(k, c)), None)
            if dup is None:
                c["dups"] = ""
                kept.append(c)
            else:
                dup["dups"] = (dup["dups"] + ";" if dup["dups"] else "") + c["tile"]
                for suf in ("_c.jpg", "_l.jpg"):
                    try:
                        (self.crops / (c.get("crop", "") + suf)).unlink()
                    except OSError:
                        pass
        # (the flakes good enough for 100x pictures first - a connected terrace of --layers of --targets-min-um2 - by
        # layer number and terrace size; then the small ones)
        tmin = float(self.a.targets_min_um2)
        lo, hi = layer_range(self.a)
        kept.sort(key=lambda c: (terrace_in_range(c, lo, hi)[0] < tmin, maybe_1l(c), c["layer"], c["colour_ok"] is False,
                                 -terrace_in_range(c, lo, hi)[0], -c[f"a{c['layer']}L_um2"]))
        for i, c in enumerate(kept, 1):
            c["id"] = i
            c["best_um2"] = round(best_terrace(c), 2)
            c["good"] = c["best_um2"] >= float(getattr(self.a, "good_min_um2", GOOD_MIN_UM2))
        self.out.mkdir(parents=True, exist_ok=True)
        with open(self.out / f"{self.name}_nips3_candidates.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, CSV_COLS, extrasaction="ignore")
            w.writeheader()
            for c in kept:
                w.writerow(c)
        sh = np.array([r["sharp"] for r in R if r.get("sharp") is not None], float)
        med = float(np.median(sh)) if len(sh) else float("nan")
        # (blur: only tiles with something on them; bare substrate has no edges, its sharpness says nothing)
        sh = np.array([r["sharp"] for r in R if r.get("sharp") is not None and r.get("substrate", 1) < 0.9], float)
        med = float(np.median(sh)) if len(sh) else float("nan")
        blurred = sorted([r["label"] for r in R if r.get("sharp") is not None and r.get("substrate", 1) < 0.9
                          and r["sharp"] < 0.5 * med])
        covered = sorted([r["label"] for r in R if r.get("substrate", 1) < 0.3])
        noise = [r["noise"] for r in R if r.get("noise") == r.get("noise") and r.get("noise") is not None]
        hc = 0 if self.cal.get("rgb") else 1          # (the histogram's channel: red with an RGB calibration, else green)
        hist = [float(v[hc]) for c in kept for v in c["layer_contrast"].values()]
        summ = dict(piece=self.name, tiles=str(self.tiles), objective=self.obj, oxide_nm=self.oxide,
                    um_per_px=round(float(abs(np.linalg.det(self.M)) ** 0.5), 5), offset_from_10x_um=list(self.off),
                    offset_100x_um=list(OFFSET_100X), n_tiles=len(self.results), n_errors=len(self.results) - len(R),
                    flat=self.flat_how, n_diffuse=int(sum(r.get("n_diffuse", 0) for r in R)), noise_green_median=round(float(np.median(noise)), 5) if noise else None,
                    sharpness_median=round(med, 4), blurred_tiles=blurred, covered_tiles=covered,
                    calibration=dict(green=self.cal.get("green", []), red=self.cal.get("red", []), rgb=self.cal.get("rgb"),
                                     status=self.cal.get("status", ""),
                                     source=self.cal.get("source", "")),
                    counts={"1L": sum(1 for c in kept if c["layer"] == 1 and not maybe_1l(c)),
                            "1L?": sum(1 for c in kept if maybe_1l(c)),
                            **{f"{k}L": sum(1 for c in kept if c["layer"] == k) for k in range(2, 5)}},
                    good_rule=dict(min_um2=float(getattr(self.a, "good_min_um2", GOOD_MIN_UM2)), layers="2L, 3L or confident 1L"),
                    region_contrast=hist, candidates=kept,
                    tile_xy={r["label"]: [r["x"], r["y"]] for r in R if "x" in r})
        self.summ = summ
        self.write_targets(kept, OFFSET_100X)
        try:
            self.chip_map(kept)
        except Exception as e:                       # (a picture for people: never stops the analysis)
            log(f"  WARNING {self.name}: chip map not made: {type(e).__name__}: {e}")
        self.keep_raw(kept)
        self.save()
        self.pending_100x = bool(self.a.wait_100x and self.root is not None and self.targets)
        if not self.pending_100x:
            self.export_done()
        log(f"  {self.name}: done, {len(kept)} candidates ("
            + ", ".join(f"{v} {k}" for k, v in summ["counts"].items()) + f"); {len(blurred)} blurred tiles; "
            f"page {self.out / 'index.html'}")


    def chip_map(self, kept, max_px=12000):
        """chip_map.jpg (and chip_map_small.jpg for the page): the scanned area put together from every tile's thumbnail,
        turned as Olympus Stream shows the camera (stage X to the right, Y down, when stream_rotate_180), with a grid in
        10x stage coordinates (mm), the scan polygon, every candidate as a dot in its layer colour and the flakes chosen
        for 100x pictures circled and numbered as on the page: to find them again, by the stage or by eye."""
        import cv2
        thd = self.out / "thumbs"
        R = [r for r in self.results if "x" in r and not r.get("error") and (thd / f"{r['label']}.jpg").is_file()]
        if not R:
            return
        px = float(abs(np.linalg.det(self.M)) ** 0.5)                 # um per camera pixel (the scan's objective)
        th0 = cv2.imread(str(thd / f"{R[0]['label']}.jpg"))
        tw_px, thh_px = th0.shape[1], th0.shape[0]
        tum = 2 * D.THUMB_DIV * px                                     # um per thumbnail pixel
        tw, thh = tw_px * tum, thh_px * tum                            # a tile's field, um
        rot = bool(self.cal.get("stream_rotate_180"))
        sx = (-1.0 if rot else 1.0) * float(np.sign(self.M[0, 0]) or 1.0)   # stage um per map pixel along x: sign
        sy = (-1.0 if rot else 1.0) * float(np.sign(self.M[1, 1]) or 1.0)
        X = np.array([r["x"] for r in R]); Y = np.array([r["y"] for r in R])
        x0, x1, y0, y1 = X.min() - tw / 2, X.max() + tw / 2, Y.min() - thh / 2, Y.max() + thh / 2
        s = max(tum, max(x1 - x0, y1 - y0) / max_px)                  # um per map pixel
        Wc, Hc = int(np.ceil((x1 - x0) / s)) + 1, int(np.ceil((y1 - y0) / s)) + 1

        def uv(x, y):       # (stage um of the scan objective -> map pixel)
            u = (x - x0) / s if sx > 0 else (x1 - x) / s
            v = (y - y0) / s if sy > 0 else (y1 - y) / s
            return u, v
        # (sx > 0: stage x grows to the right of the map - the raw frame turned 180 deg with M negative, as Stream)
        can = np.full((Hc, Wc, 3), 255, np.uint8)
        dw, dh = max(1, int(round(tw / s))), max(1, int(round(thh / s)))
        for r in R:
            im = cv2.imread(str(thd / f"{r['label']}.jpg"))
            if im is None:
                continue
            if (dw, dh) != (im.shape[1], im.shape[0]):
                im = cv2.resize(im, (dw, dh), interpolation=cv2.INTER_AREA)
            u, v = uv(r["x"], r["y"])
            a0, b0 = int(round(u - dw / 2)), int(round(v - dh / 2))
            ua, va = max(0, a0), max(0, b0)
            ub, vb = min(Wc, a0 + dw), min(Hc, b0 + dh)
            if ub > ua and vb > va:
                can[va:vb, ua:ub] = im[va - b0:vb - b0, ua - a0:ub - a0]
        fs = max(0.5, min(3.0, max(Wc, Hc) / 2500.0))                  # (text and marks grow with the map)
        lw = max(1, int(round(fs * 1.5)))
        # grid in 10x stage coordinates (the coordinates on the page's "10x" lines), mm
        ext = max(x1 - x0, y1 - y0) / 1000.0
        step = next(st for st in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0) if ext / st <= 12)
        ox, oy = self.off
        gx = np.arange(np.ceil((x0 - ox) / 1000 / step) * step, (x1 - ox) / 1000 + 1e-9, step)
        gy = np.arange(np.ceil((y0 - oy) / 1000 / step) * step, (y1 - oy) / 1000 + 1e-9, step)
        ov = can.copy()
        for g in gx:
            u, _ = uv(g * 1000 + ox, y0)
            cv2.line(ov, (int(u), 0), (int(u), Hc - 1), (255, 255, 255), lw)
            cv2.putText(can, f"x {g:.1f}", (int(u) + 4, int(28 * fs)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * fs, (255, 255, 255), lw + 1, cv2.LINE_AA)
            cv2.putText(can, f"x {g:.1f}", (int(u) + 4, int(28 * fs)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * fs, (60, 60, 60), lw, cv2.LINE_AA)
        for g in gy:
            _, v = uv(x0, g * 1000 + oy)
            cv2.line(ov, (0, int(v)), (Wc - 1, int(v)), (255, 255, 255), lw)
            cv2.putText(can, f"y {g:.1f}", (6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * fs, (255, 255, 255), lw + 1, cv2.LINE_AA)
            cv2.putText(can, f"y {g:.1f}", (6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * fs, (60, 60, 60), lw, cv2.LINE_AA)
        can = cv2.addWeighted(ov, 0.35, can, 0.65, 0)
        # the scan polygon (10x coordinates of the chip file; shifted to the scan objective's)
        try:
            cj = json.loads((self.tiles.parent / f"{self.name}_chip.json").read_text())
            P = np.array([[uv(q[0] + ox, q[1] + oy)] for q in cj.get("scan_polygon") or []], np.float32).reshape(-1, 1, 2)
            if len(P) >= 3:
                cv2.polylines(can, [P.astype(np.int32)], True, (255, 255, 255), lw)
        except (OSError, ValueError):
            pass
        LBGR = D.LAYER_BGR
        for c in kept:                                                   # every candidate: a dot in its layer colour
            u, v = uv(c["x"], c["y"])
            cv2.circle(can, (int(u), int(v)), max(2, int(3 * fs)), LBGR.get(c["layer"], (255, 255, 255)), -1, cv2.LINE_AA)
        for c in kept:                                                   # the 100x flakes: circled and numbered
            if not c.get("target"):
                continue
            u, v = uv(c["x"], c["y"])
            r0 = int(14 * fs)
            cv2.circle(can, (int(u), int(v)), r0, (255, 255, 255), lw + 2, cv2.LINE_AA)
            cv2.circle(can, (int(u), int(v)), r0, (0, 0, 220), lw, cv2.LINE_AA)
            lab = f"#{c['id']}"
            cv2.putText(can, lab, (int(u) + r0 + 2, int(v) - r0 // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * fs, (255, 255, 255), lw + 2, cv2.LINE_AA)
            cv2.putText(can, lab, (int(u) + r0 + 2, int(v) - r0 // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * fs, (0, 0, 200), lw, cv2.LINE_AA)
        # legend and scale bar
        L = int(round(1000.0 * step / s))
        cv2.rectangle(can, (8, Hc - int(60 * fs)), (8 + max(L, int(330 * fs)), Hc - 6), (255, 255, 255), -1)
        cv2.line(can, (16, Hc - int(18 * fs)), (16 + L, Hc - int(18 * fs)), (40, 40, 40), lw + 1)
        cv2.putText(can, f"{step * 1000:g} um", (16, Hc - int(28 * fs)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * fs, (40, 40, 40), lw, cv2.LINE_AA)
        cv2.putText(can, "dots: 1L yellow 2L green 3L cyan; red circles: 100x flakes; grid: 10x stage mm",
                    (16 + L + int(16 * fs), Hc - int(18 * fs)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * fs, (40, 40, 40), lw, cv2.LINE_AA)
        cv2.imwrite(str(self.out / "chip_map.jpg"), can, [cv2.IMWRITE_JPEG_QUALITY, 88])
        k = 1600.0 / max(Wc, Hc)
        small = cv2.resize(can, (max(1, int(Wc * k)), max(1, int(Hc * k))), interpolation=cv2.INTER_AREA) if k < 1 else can
        cv2.imwrite(str(self.out / "chip_map_small.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
        self.summ["chip_map"] = dict(file="chip_map.jpg", small="chip_map_small.jpg", um_per_px=round(s, 3),
                                     size_px=[Wc, Hc], grid_mm=step, stream_orientation=rot)
        log(f"  {self.name}: chip map {Wc} x {Hc} px ({s:.2f} um per pixel) -> chip_map.jpg")

    def keep_raw(self, kept):
        """--keep-raw candidates / targets: the raw 50x frames of the other tiles deleted once the piece is analysed
        (their metadata and a half-size colour preview stay; the chip map is made already).  all: nothing deleted."""
        mode = str(getattr(self.a, "keep_raw", "all") or "all").lower()
        if mode not in ("candidates", "targets"):
            return
        import cv2
        keep = set()
        for c in kept:
            if mode == "candidates" or c.get("target"):
                keep.add(c["tile"])
                keep.update(q for q in str(c.get("dups") or "").split(";") if q)
        for r in self.results:
            lbl = r.get("label")
            if lbl and lbl not in keep:
                self.drop_raw(lbl)
        n, freed = self.raw_dropped
        self.summ["raw_tiles"] = dict(mode=mode, kept=len(keep), deleted=n, freed_gb=round(freed / 1e9, 2))
        log(f"  {self.name}: raw frames kept for {len(keep)} tiles ({mode}); {n} deleted, {freed / 1e9:.2f} GB freed")

    def drop_raw(self, lbl):
        """A tile's raw frame deleted (--keep-raw): its metadata stays, its colour.jpg becomes a half-size preview."""
        import cv2
        d = self.tiles / lbl
        n, freed = self.raw_dropped
        for f in d.glob("*.tif"):
            try:
                freed += f.stat().st_size
                f.unlink()
                n += 1
            except OSError:
                pass
        cj = d / "colour.jpg"
        im = cv2.imread(str(cj)) if cj.is_file() else None
        if im is not None and im.shape[1] > 1000:                # (a preview for people: half size)
            b = cj.stat().st_size
            cv2.imwrite(str(cj), cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            freed += b - cj.stat().st_size
        self.raw_dropped = (n, freed)

    def save(self):
        (self.out / f"{self.name}_nips3.json").write_text(json.dumps(self.summ, indent=1))
        try:
            from .page import write_page
            write_page(self.out / "index.html", self.summ)
        except Exception as e:
            log(f"  ERROR {self.name}: page not written: {type(e).__name__}: {e}")

    def export_done(self):
        (self.out / "export_done.json").write_text(json.dumps({"piece": self.name, "time": time.strftime("%Y-%m-%d %H:%M:%S")}))

    def write_targets(self, kept, off100):
        """The good flakes for the scan program's 100x step: <root>/<name>_targets.csv (run mode only; written even
        when empty, so that the scan does not wait for it).  Good: a connected terrace of one of the --layers (1-3 by
        default) of at least --targets-min-um2; the page's good flakes (c["good"]) first, largest first; then the
        fewest layers first, then the largest terrace; at most --max-targets.  Their positions for the 100x objective (10x + off100) and their 10x focus (the tile's focus
        minus its objective's offset)."""
        if self.root is None:
            return
        lo, hi = layer_range(self.a)
        tr = {id(c): terrace_in_range(c, lo, hi) for c in kept}
        good = [c for c in kept if tr[id(c)][1] is not None and tr[id(c)][0] >= self.a.targets_min_um2]
        # (the page's good flakes first, largest first, so that --max-targets never leaves one out for smaller ones;
        # then the rest: a "1L?" flake - its 1L terraces only 1.8-2.8 um wide - after the others, often a rim or
        # residue)
        good.sort(key=lambda c: (not c.get("good"), -float(c.get("best_um2") or 0) if c.get("good") else 0.0,
                                 tr[id(c)][1] == 1 and maybe_1l(c), tr[id(c)][1], -tr[id(c)][0]))
        # (one 100x picture per place: a flake within 30 um of one already chosen is in its 112 x 84 um field;
        # 20261123_run_3 imaged the same flake twice, its 2L part split off by a tile border)
        picked = []
        for c in good:
            if not any(abs(c["x10"] - q["x10"]) < 30.0 and abs(c["y10"] - q["y10"]) < 30.0 for q in picked):
                picked.append(c)
        good = picked[: max(0, int(self.a.max_targets))]
        rows = []
        for k, c in enumerate(good, 1):
            lay = "-".join(str(L) for L in range(lo, hi + 1) if c.get(f"a{L}L_um2", 0) > 0)
            label = f"{k:02d}_N{c['id']:03d}_{lay}L"
            zt = self.ztile.get(c["tile"])
            z10 = (zt - self.dz) if (zt is not None and self.dz is not None) else ""
            c["target"] = label
            rows.append(dict(order=k, label=label, flake_id=f"N{c['id']:03d}", stage_x_um=round(c["x10"] + off100[0], 2),
                             stage_y_um=round(c["y10"] + off100[1], 2), z10_um=round(z10, 2) if z10 != "" else "",
                             thickness_nm="", x10_um=c["x10"], y10_um=c["y10"], area_1L_um2=c["a1L_um2"],
                             area_2L_um2=c["a2L_um2"], area_3L_um2=c["a3L_um2"], piece_um2=c.get("piece_um2"), tile=c["tile"]))
        self.targets = rows
        p = self.root / f"{self.name}_targets.csv"
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, TARGET_COLS)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, p)
        self.summ["targets_100x"] = dict(file=str(p), min_um2=self.a.targets_min_um2, layers=[lo, hi], n=len(rows),
                                         offset_100x_um=list(off100))
        log(f"  {self.name}: {len(rows)} flakes for 100x pictures (a {lo}-{hi}L terrace of {self.a.targets_min_um2:g} um2 "
            f"or more) -> {p.name}")

    def attach_100x(self):
        """The scan program's 100x pictures of this piece's targets (<root>/<name>_100x/<name>_<label>_100x_NNN_colour.png,
        the camera's own colour picture) on its page, as Stream saves them (turned, its label and scale bar)."""
        import cv2
        d = self.root / f"{self.name}_100x"
        n = 0
        # (the scan's 100x index: each picture's label and stage position.  A picture whose label is not among this
        # list's targets - an older run analysed again, its candidates numbered otherwise - goes to the candidate
        # within 20 um of where it was taken)
        idx = []
        try:
            with open(d / f"{self.name}_100x_index.csv", newline="", encoding="utf-8") as fh:
                idx = [r for r in csv.DictReader(fh) if r.get("file")]
        except OSError:
            pass
        labels = {c.get("target") for c in self.summ["candidates"] if c.get("target")}
        by_pos = {}
        for r in idx:
            if r.get("label") in labels:
                continue
            try:
                x, y = float(r["stage_x_um"]), float(r["stage_y_um"])
            except (KeyError, ValueError):
                continue
            best = min(self.summ["candidates"], key=lambda c: (c["x100"] - x) ** 2 + (c["y100"] - y) ** 2, default=None)
            if best is not None and ((best["x100"] - x) ** 2 + (best["y100"] - y) ** 2) ** 0.5 <= 20.0 and id(best) not in by_pos:
                by_pos[id(best)] = d / r["file"].replace(".tif", "_colour.png")
                best.setdefault("target", r["label"])
        for c in self.summ["candidates"]:
            lab = c.get("target")
            if not lab:
                continue
            pics = sorted(d.glob(f"{self.name}_{lab}_100x_*_colour.png")) if d.is_dir() else []
            if not pics and id(c) in by_pos and by_pos[id(c)].is_file():
                pics = [by_pos[id(c)]]
            if not pics:
                continue
            im = cv2.imread(str(pics[-1]))
            if im is None:
                continue
            im = stream_look(im, PX_10X_UM / 10.0 * 1920.0 / im.shape[1], 100.0,
                             rotate_180=bool(self.cal.get("stream_rotate_180")))
            (self.out / "100x").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.out / "100x" / f"{lab}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            c["pic100"] = f"100x/{lab}.jpg"
            n += 1
        log(f"  {self.name}: {n} of {len(self.targets)} 100x pictures added to the page")
        try:
            self.attach_5x()
        except Exception as e:                       # (pictures for people: never stops the analysis)
            log(f"  WARNING {self.name}: 5x pictures not added: {type(e).__name__}: {e}")
        self.save()
        self.export_done()
        self.pending_100x = False

    def attach_5x(self):
        """The scan program's 5x pictures (<root>/<name>_5x/: overview_5x) on the page: as Stream saves them (turned,
        its label and scale bar), each flake of the picture circled and numbered as on the page; c["pic5"] the picture
        of each."""
        import cv2
        d = self.root / f"{self.name}_5x"
        try:
            with open(d / f"{self.name}_5x_index.csv", newline="", encoding="utf-8") as fh:
                rows = [r for r in csv.DictReader(fh) if r.get("file")]
        except OSError:
            return
        C = self.summ["candidates"]
        by_lab = {c.get("target"): c for c in C if c.get("target")}
        files = {}
        for r in rows:
            c = by_lab.get(r.get("label"))
            if c is None:                            # (an older run analysed again: the candidate where it was)
                try:
                    x, y = float(r["x10_um"]), float(r["y10_um"])
                except (KeyError, ValueError):
                    continue
                c = min(C, key=lambda q: (q["x10"] - x) ** 2 + (q["y10"] - y) ** 2, default=None)
                if c is None or ((c["x10"] - x) ** 2 + (c["y10"] - y) ** 2) ** 0.5 > 30.0:
                    continue
            files.setdefault(r["file"], []).append((c, float(r["px"]), float(r["py"])))
        (self.out / "5x").mkdir(parents=True, exist_ok=True)
        n = 0
        for f, items in files.items():
            im = cv2.imread(str(d / f))
            if im is None:
                continue
            H, W = im.shape[:2]
            im = D.as_stream(im, self.cal)
            rot = bool(self.cal.get("stream_rotate_180"))
            mark_flakes(im, [((W - 1 - px, H - 1 - py) if rot else (px, py)) + (f"#{c['id']}",) for c, px, py in items])
            im = stream_look(im, 2.0 * PX_10X_UM * 1920.0 / W, 5.0, rotate_180=False)   # (turned above)
            cv2.imwrite(str(self.out / "5x" / f), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
            for c, _, _ in items:
                c["pic5"] = f"5x/{f}"
                n += 1
        log(f"  {self.name}: {n} flakes on {len(files)} 5x pictures added to the page")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m flakeid.nips3", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="a tile folder (<piece>_tiles), or the run folder with --run")
    ap.add_argument("-o", "--out", required=True, help="results folder (one sub-folder per piece)")
    ap.add_argument("--run", help="the run file in the folder (<name>_run_<n>.json): its NiPS3 pieces")
    ap.add_argument("--follow", action="store_true", help="with --run: follow the scan as it writes the tiles")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cal", help="layer calibration JSON (default flakeid/profiles/nips3_layers.json)")
    ap.add_argument("--flat", help="a flat-field .npz (flakeid.mm.FlatField) instead of one from the tiles")
    ap.add_argument("--min-area", type=float, default=0.8, help="smallest region / layer area kept, um2 (default 0.8)")
    ap.add_argument("--targets-min-um2", type=float, default=5.0, help="run mode: flakes with a connected 1-3L terrace of "
                    "at least this many um2 go into <piece>_targets.csv for the scan's 100x pictures (default 5)")
    ap.add_argument("--layers", type=int, nargs=2, default=[1, 3], metavar=("MIN", "MAX"),
                    help="run mode: the layer numbers whose terrace counts for the 100x targets (default 1 3; 1-4)")
    ap.add_argument("--max-targets", type=int, default=30, help="at most this many 100x targets per piece (default 30)")
    ap.add_argument("--keep-raw", choices=("all", "candidates", "targets"), default="all",
                    help="raw 50x frames kept once a piece is analysed: all (default); candidates (tiles with a reported "
                         "region); targets (tiles with a 100x flake).  The others keep metadata and a half-size preview")
    ap.add_argument("--wait-100x", action="store_true", help="run mode: wait for the scan's 100x pictures and add them "
                    "to the pages (until the run file says done)")
    ap.add_argument("--good-min-um2", type=float, default=GOOD_MIN_UM2, help="the page's Good flakes tab: a connected "
                    "2L / 3L / confident-1L terrace of at least this many um2 (default %(default)g)")
    ap.add_argument("--no-filter", action="store_true", help="no terrace width / 1L density filter (the analysis "
                    "before 2026-12-03: every 1L-coloured rim and residue patch is reported)")
    ap.add_argument("--min-edge", type=float, default=0.3, help="edge sharpness a region needs (default 0.3; a flake "
                    "~0.7, a halo or brightness ramp ~0.1; 0 = no test)")
    a = ap.parse_args(argv)
    cal = D.load_calibration(a.cal)
    if cal.get("rgb"):
        log(f"flakeid.nips3: calibration {a.cal or D.PROFILE.name} ({cal.get('status', '')}): RGB contrast "
            + ", ".join(f"{k + 1}L ({', '.join(f'{v * 100:+.0f}' for v in vec)}) %" for k, vec in enumerate(cal["rgb"]))
            + f", tolerance {float(cal.get('tol', 0.07)) * 100:.0f} %")
    else:
        log(f"flakeid.nips3: calibration {a.cal or D.PROFILE.name} ({cal.get('status', '')}): green "
            + ", ".join(f"{k + 1}L {v * 100:+.1f} %" for k, v in enumerate(cal["green"])))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.run:
        tdir = Path(a.folder)
        name = tdir.name.rsplit("_tiles", 1)[0] if "_tiles" in tdir.name else tdir.name
        p = Piece(name, tdir, out, cal, a)
        while not p.finished:
            if not p.step(complete=True):
                break
        p.finish()
        return 0
    root = Path(a.folder)
    pieces = {}
    last_change, last_mtime = time.time(), 0.0
    while True:
        try:
            runf = root / a.run
            mt = runf.stat().st_mtime
            R = json.loads(runf.read_text())
        except (OSError, ValueError):
            time.sleep(2)
            continue
        if mt != last_mtime:
            last_mtime, last_change = mt, time.time()
        run_over = str(R.get("state", "")) in DONE_RUN or not a.follow
        busy = False
        for pc in R.get("pieces", []):
            if str(pc.get("material", "")).lower() != "nips3":
                continue
            nm = pc["name"]
            if nm not in pieces:
                td = root / pc.get("tiles", nm + "_tiles")
                alts = sorted(root.glob(nm + "_tiles_*"))          # (a folder of that name existed: _tiles_2, ...)
                if alts and not td.is_dir():
                    td = alts[-1]
                pieces[nm] = Piece(nm, td, out, cal, a)
                pieces[nm].root = root
            P = pieces[nm]
            if P.finished:
                continue
            complete = run_over or str(pc.get("state", "")) in DONE_PIECE
            if P.step(complete):
                busy = True
                last_change = time.time()
        if run_over and all(p.finished for p in pieces.values()):
            if any(p.pending_100x for p in pieces.values()):
                if str(R.get("state", "")) in FINAL_RUN or time.time() - last_change > IDLE_END_S:
                    for p in pieces.values():
                        if p.pending_100x:
                            p.attach_100x()
                    break
                time.sleep(5)
                continue
            break
        if a.follow and time.time() - last_change > IDLE_END_S:
            log(f"  no new tiles and no change to {a.run} for {IDLE_END_S / 60:.0f} min: the scan is taken as ended")
            for p in pieces.values():
                while not p.finished and p.step(complete=True):
                    pass
                p.finish()
                if p.pending_100x:
                    p.attach_100x()
            break
        if not busy:
            time.sleep(3)
    log("NiPS3 analysis finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
