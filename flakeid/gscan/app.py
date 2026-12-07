"""The glovebox flake scanner's window: which flakes are wanted, Start scan, and the sorted results.

    python -m flakeid.gscan [--settings scan_settings.json]

The window itself never touches the microscope.  "Start scan" starts the scan job as its own process (engine.py: the
original program's scan, its live view and log window); when that ends the 100x pictures are sorted (collect.py) and
the results page opens.  "Sort again" does only the sorting, on any finished scan, with the values in the window now.

NiPS3 (material "nips3"): the window shows the layers / terrace area / pictures boxes instead of the thickness ones;
the scan is the original program's NiPS3 scan (50x tiles, flakeid.nips3, 100x pictures of the flakes those boxes
choose), and at the end its candidates pages open (one per chip; they have their own filters, so there is no sorting).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import criteria as C

ROOT = Path(__file__).resolve().parents[2]
GB_PER_SCAN = 4.5           # disk a scan needs: 99 tiles 0.6 GB, each 100x picture 14 MB (raw frame + colour copy)
GB_PER_CM2_NIPS3 = 12.0     # NiPS3: ~2,900 50x tiles per cm2 of chip at 5 % overlap, ~4.1 MB each (compressed raw
                            # 3.8 MB + colour 0.34 MB, 2026-12-03); with nips3_keep_raw "candidates" ~1.5 GB per cm2 kept
S_PER_PICTURE = 7.0         # one 100x picture: move, autofocus, 4 frames (raw_3: 30 pictures in 3.4 min)


class App:
    def __init__(self, settings_file):
        from ..scope.settings import load
        from ..scope.ui import apply_theme, dpi_aware, set_icon
        self.settings_file = str(settings_file)
        self.s = load(self.settings_file if Path(self.settings_file).is_file() else None,
                      **({} if Path(self.settings_file).is_file() else {"hardware": "bx53m"}))
        self.local = Path(self.s.local_root or "C:/FlakeScans")
        self.crit_file = self.local / "scanner_criteria.json"
        self.q = queue.Queue()
        self.proc = None
        self.busy = False
        dpi_aware()
        self.root = tk.Tk()
        self._icons = set_icon(self.root)
        apply_theme(self.root, self.s.ui_theme)
        self.root.title("Glovebox flake scanner")
        self.build(C.load(self.crit_file))
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self.pump)

    # ---- the window
    def build(self, c):
        f = ttk.Frame(self.root, padding=14)
        f.pack(fill="both", expand=True)
        self.v = {}

        def entry(parent, key, value, width=8):
            self.v[key] = tk.StringVar(value=f"{value:g}" if isinstance(value, float) else str(value))
            e = ttk.Entry(parent, textvariable=self.v[key], width=width)
            return e

        def row(parent, r, label, *widgets, hint=""):
            """One labelled row; returns its widgets (rows of one material are hidden for the others)."""
            lab = ttk.Label(parent, text=label)
            lab.grid(row=r, column=0, sticky="w", pady=4, padx=(0, 12))
            box = ttk.Frame(parent)
            box.grid(row=r, column=1, sticky="w")
            for w in widgets:
                w = w(box) if callable(w) else w
                w.pack(side="left", padx=(0, 6))
            out = [lab, box]
            if hint:
                h = ttk.Label(parent, text=hint, foreground="#9a96b8", wraplength=430, justify="left")
                h.grid(row=r, column=2, sticky="w", padx=(12, 0))
                out.append(h)
            return out

        ttk.Label(f, text="Flakes wanted", font=("Segoe UI", 13, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
        w = ttk.Frame(f)
        w.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 10))
        self.v["material"] = tk.StringVar(value=c.material)
        row(w, 0, "Material, oxide",
            lambda b: ttk.Combobox(b, textvariable=self.v["material"], values=("hbn", "graphite", "nips3"), width=9, state="readonly"),
            lambda b: ttk.Label(b, text="on"), lambda b: entry(b, "oxide_nm", float(c.oxide_nm), 6), lambda b: ttk.Label(b, text="nm SiO2 (nominal)"),
            hint="The colour model here is fitted for hBN on ~285 nm oxide; the real oxide is read from the substrate colour.")
        hbn = []                                # (the rows of hBN / graphite; NiPS3 has its own below)
        hbn += row(w, 1, "Thickness", lambda b: entry(b, "thickness_min_nm", float(c.thickness_min_nm)), lambda b: ttk.Label(b, text="to"),
            lambda b: entry(b, "thickness_max_nm", float(c.thickness_max_nm)), lambda b: ttk.Label(b, text="nm"),
            hint="From the colour; not checked against AFM yet. Flakes whose thickness is unknown or ambiguous are kept as \"possible\", never dropped.")
        hbn += row(w, 2, "Size of the flat area", lambda b: entry(b, "size_min_um", float(c.size_min_um)), lambda b: ttk.Label(b, text="to"),
            lambda b: entry(b, "size_max_um", float(c.size_max_um)), lambda b: ttk.Label(b, text="\u00b5m across (0 = no upper limit)"),
            hint="The largest circle that fits in the flake's flat, one-colour area.")
        hbn += row(w, 3, "Cleanliness: at least", lambda b: entry(b, "clean_pct", float(round(c.clean_min * 100))), lambda b: ttk.Label(b, text="% clean"),
            hint="Share of the flake that is flat and clean in the 100x picture. 0 = any; speckled or stepped flakes are 20\u201340 %, clean ones 75 % and up.")
        hbn += row(w, 4, "Real flake, not glue: at least", lambda b: entry(b, "real_cut", float(c.real_cut)), lambda b: ttk.Label(b, text="probability (0.5 usual)"),
            hint="The 100x sorter. Lower keeps more doubtful pictures; pictures between 0.15 and this are listed as \"not sure\", below as glue.")
        nips = []
        nips += row(w, 5, "Layers", lambda b: entry(b, "nips3_layers_min", int(c.nips3_layers_min), 4), lambda b: ttk.Label(b, text="to"),
                    lambda b: entry(b, "nips3_layers_max", int(c.nips3_layers_max), 4), lambda b: ttk.Label(b, text="(1\u20134)"),
                    hint="NiPS3 is scanned with the 50x objective; layers from its contrast. The layer calibration (flakeid/profiles/nips3_layers.json, 285 nm oxide) is "
                         "PROVISIONAL until measured on flakes of known layer number.")
        nips += row(w, 6, "Terrace area: at least", lambda b: entry(b, "nips3_min_um2", float(c.nips3_min_um2), 6),
                    lambda b: ttk.Label(b, text="\u00b5m\u00b2"),
                    hint="A flake gets a 100x picture when it has one connected terrace of those layers this large. Every "
                         "candidate (1\u20134 layers, any size) is on the results page either way.")
        nips += row(w, 7, "100x pictures: at most", lambda b: entry(b, "nips3_max_pictures", int(c.nips3_max_pictures), 5),
                    lambda b: ttk.Label(b, text="per chip"),
                    hint=f"Fewest layers first, then the largest terrace. 0 = no 100x step (50x scan and candidates page only). "
                         f"About {S_PER_PICTURE:.0f} s per picture.")

        ttk.Separator(f).grid(row=2, column=0, columnspan=3, sticky="ew", pady=6)
        ttk.Label(f, text="Scan", font=("Segoe UI", 13, "bold")).grid(row=3, column=0, columnspan=3, sticky="w")
        g = ttk.Frame(f)
        g.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 10))
        self.v["name"] = tk.StringVar(value="")
        row(g, 0, "Name", lambda b: ttk.Entry(b, textvariable=self.v["name"], width=24),
            hint="Letters, digits, - and _. Empty = today's date. The chip becomes <name>_1.")
        self.v["thin_search"] = tk.BooleanVar(value=bool(c.thin_search))
        hbn += row(g, 1, "Thin-flake search", lambda b: ttk.Checkbutton(b, variable=self.v["thin_search"], text="on, up to"),
            lambda b: entry(b, "thin_max_targets", int(c.thin_max_targets), 5), lambda b: ttk.Label(b, text="extra 100x pictures per chip"),
            hint="Also looks for ~1\u20135 nm hBN, too faint for the normal search. Not yet proven on this camera: many of its finds may be "
                 f"glue, which the 100x sorter removes. About {S_PER_PICTURE:.0f} s per picture.")
        hbn += row(g, 2, "At most", lambda b: entry(b, "pictures_per_cm2", float(c.pictures_per_cm2)), lambda b: ttk.Label(b, text="100x pictures per cm\u00b2 of chip"),
            hint="Every flake found at 10x is photographed up to this number (best-scoring first). The test chip had ~420 per cm\u00b2.")
        self.v["skip_thick_at_10x"] = tk.BooleanVar(value=bool(c.skip_thick_at_10x))
        hbn += row(g, 3, "Faster", lambda b: ttk.Checkbutton(b, variable=self.v["skip_thick_at_10x"],
                                                       text="do not photograph flakes clearly thicker than the window"),
            hint="Off: everything is photographed and sorted afterwards (safest). The thin end is never cut at 10x.")
        self.v["copy_to"] = tk.StringVar(value=c.copy_to)
        row(g, 4, "Copy the results to", lambda b: ttk.Entry(b, textvariable=self.v["copy_to"], width=44),
            lambda b: ttk.Button(b, text="Browse...", command=self.browse), hint="Optional. They always stay in " + str(self.local / "results") + ".")

        bar = ttk.Frame(f)
        bar.grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 4))
        self.start_b = ttk.Button(bar, text="Start scan", style="Accent.TButton", command=self.start, width=18)
        self.start_b.pack(side="left", padx=(0, 10))
        self.check_b = ttk.Button(bar, text="Check the hardware (nothing moves)", command=self.check)
        self.check_b.pack(side="left", padx=(0, 10))
        self.live_b = ttk.Button(bar, text="Live view...", command=self.live)
        self.live_b.pack(side="left", padx=(0, 10))
        self.setup_b = ttk.Button(bar, text="Setup and calibration...", command=self.setup_window)
        self.setup_b.pack(side="left", padx=(0, 10))
        ttk.Separator(f).grid(row=6, column=0, columnspan=3, sticky="ew", pady=6)
        old = ttk.Frame(f)
        old.grid(row=7, column=0, columnspan=3, sticky="w")
        ttk.Label(old, text="Earlier scan:").pack(side="left", padx=(0, 6))
        self.v["run"] = tk.StringVar()
        self.run_box = ttk.Combobox(old, textvariable=self.v["run"], width=28, state="readonly")
        self.run_box.pack(side="left", padx=(0, 6))
        self.sort_b = ttk.Button(old, text="Sort again with the values above", command=self.sort_again)
        self.sort_b.pack(side="left", padx=(0, 6))
        self.open_b = ttk.Button(old, text="Open its results", command=self.open_results)
        self.open_b.pack(side="left")
        free = self.free_gb()
        self.status = tk.StringVar(value="Ready.  Close Olympus Stream before a scan."
                                   + (f"  WARNING: only {free:.1f} GB free on the disk; a scan needs about {GB_PER_SCAN:g} GB."
                                      if free is not None and free < 2 * GB_PER_SCAN else ""))
        ttk.Label(f, textvariable=self.status, font=("Segoe UI", 10, "bold"), wraplength=980, justify="left").grid(row=8, column=0, columnspan=3, sticky="w", pady=(10, 4))
        self.log_w = tk.Text(f, height=12, width=120, wrap="word", state="disabled", font=("Consolas", 9), bg="#101014", fg="#d8d8e0")
        self.log_w.grid(row=9, column=0, columnspan=3, sticky="nsew")
        f.rowconfigure(9, weight=1)
        f.columnconfigure(2, weight=1)
        self.hbn_rows, self.nips3_rows = hbn, nips
        self.v["material"].trace_add("write", lambda *_: self.material_changed())
        self.material_changed()
        self.refresh_runs()

    def material_changed(self):
        """The rows of the material chosen shown, the others hidden."""
        n = self.v["material"].get() == "nips3"
        for ws, on in ((self.hbn_rows, not n), (self.nips3_rows, n)):
            for x in ws:
                x.grid() if on else x.grid_remove()

    def browse(self):
        d = filedialog.askdirectory(title="Copy the results to", initialdir=self.v["copy_to"].get() or str(Path.home()))
        if d:
            self.v["copy_to"].set(d)

    def refresh_runs(self, select=None):
        from .collect import runs
        try:
            self.runs = {name: p for name, p, _ in runs(self.local)}
        except OSError:
            self.runs = {}
        self.run_box["values"] = list(self.runs)
        if select in self.runs:
            self.v["run"].set(select)
        elif self.runs and self.v["run"].get() not in self.runs:
            self.v["run"].set(next(iter(self.runs)))

    # ---- values
    def criteria(self):
        """The window's values as Criteria (saved for the next start), or None with a message when one is not a number."""
        def num(key, what):
            try:
                return float(self.v[key].get().strip().replace(",", ".") or 0)
            except ValueError:
                raise ValueError(f"{what}: \"{self.v[key].get()}\" is not a number")
        try:
            c = C.Criteria(material=self.v["material"].get(), oxide_nm=num("oxide_nm", "Oxide") or 285.0,
                           thickness_min_nm=num("thickness_min_nm", "Thickness"), thickness_max_nm=num("thickness_max_nm", "Thickness"),
                           size_min_um=num("size_min_um", "Size"), size_max_um=num("size_max_um", "Size"),
                           clean_min=num("clean_pct", "Cleanliness") / 100.0, real_cut=num("real_cut", "Real-flake probability") or 0.5,
                           thin_search=bool(self.v["thin_search"].get()), thin_max_targets=int(num("thin_max_targets", "Thin-flake pictures")),
                           pictures_per_cm2=num("pictures_per_cm2", "Pictures per cm2") or 600.0,
                           skip_thick_at_10x=bool(self.v["skip_thick_at_10x"].get()), copy_to=self.v["copy_to"].get().strip(),
                           nips3_layers_min=int(num("nips3_layers_min", "Layers") or 1), nips3_layers_max=int(num("nips3_layers_max", "Layers") or 3),
                           nips3_min_um2=num("nips3_min_um2", "Terrace area"),
                           nips3_max_pictures=int(num("nips3_max_pictures", "100x pictures"))).clean()
        except ValueError as e:
            messagebox.showerror("Glovebox flake scanner", str(e), parent=self.root)
            return None
        try:
            C.save(self.crit_file, c)
        except OSError:
            pass
        return c

    # ---- jobs (each its own process; its output into the log)
    def log(self, text):
        self.q.put(("log", text))

    def pump(self):
        try:
            while True:
                kind, x = self.q.get_nowait()
                if kind == "log":
                    self.log_w.configure(state="normal")
                    self.log_w.insert("end", x.rstrip("\n") + "\n")
                    self.log_w.see("end")
                    self.log_w.configure(state="disabled")
                elif kind == "status":
                    self.status.set(x)
                elif kind == "call":
                    x()
        except queue.Empty:
            pass
        self.root.after(100, self.pump)

    def set_busy(self, on, status=None):
        self.busy = on
        for b in (self.start_b, self.check_b, self.sort_b, self.live_b) + tuple(getattr(self, "setup_btns", ())):
            if b.winfo_exists():                        # (the setup window's buttons: gone when it was closed)
                b.configure(state="disabled" if on else "normal")
        if status:
            self.status.set(status)

    def spawn(self, args, then, quiet=()):
        """python -m <args> in the program folder; its output into the log; then(exit code) in the window's thread."""
        env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(ROOT), OPENCV_LOG_LEVEL="ERROR")
        env.setdefault("FLAKEID_ORIG_PATH", os.environ.get("PATH", ""))
        exe = sys.executable
        if exe.lower().endswith("pythonw.exe"):                 # (started without a console: the jobs too)
            exe = exe
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen([exe, "-u", "-m"] + list(args), cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=flags)

        def follow(p=self.proc):
            for line in p.stdout:
                if not any(k in line for k in quiet):
                    self.log(line)
            code = p.wait()
            self.q.put(("call", lambda: then(code)))
        threading.Thread(target=follow, daemon=True).start()

    def start(self):
        c = self.criteria()
        if c is None or self.busy:
            return
        free = self.free_gb()
        nips3 = c.material == "nips3"
        if nips3 and free is not None and free < 2 * GB_PER_CM2_NIPS3:
            if not messagebox.askokcancel(
                    "Disk nearly full",
                    f"Only {free:.1f} GB are free on {self.local.anchor or self.local}.  A NiPS3 scan keeps its 50x tiles, about "
                    f"{GB_PER_CM2_NIPS3:g} GB per cm\u00b2 of chip (the scan checks each chip's need before its tiles and stops "
                    f"when less than {self.s.min_free_gb:g} GB are left).\n\nFree some space first, or continue anyway.",
                    icon="warning", parent=self.root):
                return
        elif not nips3 and free is not None and free < GB_PER_SCAN:
            if not messagebox.askokcancel(
                    "Disk nearly full",
                    f"Only {free:.1f} GB are free on {self.local.anchor or self.local}.  A scan keeps its raw pictures (about "
                    f"{GB_PER_SCAN:g} GB for a 0.5 cm² chip with 250 100x pictures), and a full disk stops it part-way.\n\n"
                    f"Free some space first (old <chip>_tiles and <chip>_100x folders in {self.local} of scans that will not be "
                    "sorted again), or continue anyway.", icon="warning", parent=self.root):
                return
        if not messagebox.askokcancel(
                "Start scan",
                "Before the scan starts:\n\n"
                "  \u2022  Olympus Stream is closed (it holds the stage and the camera).\n"
                "  \u2022  The chip is on the stage and nothing can be hit: the stage and the focus move by themselves, and "
                + ("the nosepiece turns by itself (10x for the outline, 50x for the scan, 100x for the pictures).\n" if nips3 else
                   "the nosepiece turns by itself (10x for the scan, 100x for the pictures).\n")
                + "  \u2022  The manual focus wheel is where it was when the focus limit was calibrated (at its stop).\n"
                "  \u2022  The light path is as it was for the flat fields (same aperture and filters).\n\n"
                f"Wanted: {c.describe()}.\n\n"
                "Next a live view opens: put the cross on each corner of the area to scan, \"Add point\", then \"Finish polygon\" and \"Done\".",
                parent=self.root):
            return
        name = "".join(ch for ch in self.v["name"].get().strip() if ch.isalnum() or ch in "-_")
        jobs = self.local / "scanner_jobs"
        jobs.mkdir(parents=True, exist_ok=True)
        self.job = jobs / (time.strftime("%Y%m%d_%H%M%S") + ".json")
        self.job.write_text(json.dumps(dict(criteria=C.asdict(c), settings=C.scan_settings(c, name or time.strftime("%Y%m%d"))), indent=1),
                            encoding="utf-8")
        self.job_crit = c
        self.log(f"==== scan: {c.describe()}")
        self.set_busy(True, "Scan running: its own windows are open (live view, then the scan log with Stop and Pause).")
        self.spawn(["flakeid.gscan.engine", "--settings", self.settings_file, "--job", str(self.job)], self.scan_ended)

    def free_gb(self):
        import shutil
        try:
            return shutil.disk_usage(str(self.local if self.local.is_dir() else self.local.anchor)).free / 1e9
        except OSError:
            return None

    def scan_ended(self, code):
        res = {}
        try:
            res = json.loads(Path(str(self.job)[:-5] + ".result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        run_file = res.get("run_file")
        if not run_file or not Path(run_file).is_file():
            self.set_busy(False, "The scan did not start (cancelled, or the microscope could not be opened): see the log below.")
            return
        run = Path(run_file).stem
        self.refresh_runs(select=run)
        from .collect import nips3_pages
        if nips3_pages(run_file) is not None:
            how = "finished" if res.get("ok") and not res.get("stopped") else "stopped early"
            return self.show_nips3(run, run_file, res.get("results") or None, f"{run} {how}.")
        if not any((Path(run_file).parent / f"{p['name']}_100x").is_dir() for p in json.loads(Path(run_file).read_text()).get("pieces", [])):
            self.set_busy(False, f"{run}: the scan ended before any 100x picture was taken; nothing to sort.")
            return
        how = "finished" if res.get("ok") and not res.get("stopped") else "stopped early: sorting the pictures taken so far"
        self.sort(run, self.job_crit, f"{run} {how}.  Sorting the 100x pictures ...", results=res.get("results") or None)

    def sort(self, run, c, status, results=None):
        self.set_busy(True, status)
        args = ["flakeid.gscan.collect", str(self.runs.get(run, run)), "--criteria", str(self.crit_file), "--settings", self.settings_file]
        if results:
            args += ["--results", results]

        def done(code):
            out = self.sorted_dir(run, results)
            if code == 0 and (out / "index.html").is_file():
                n = {}
                try:
                    n = json.loads((out / "flakes.json").read_text(encoding="utf-8")).get("counts", {})
                except (OSError, ValueError):
                    pass
                self.set_busy(False, f"{run}: {n.get('match', 0)} wanted, {n.get('possible', 0)} possibly wanted, {n.get('other', 0)} other real flakes, "
                                     f"{n.get('doubtful', 0)} not sure, {n.get('glue', 0)} glue.  Results: {out}")
                if c.copy_to:
                    self.copy_sorted(out, Path(c.copy_to) / run / "sorted")
                webbrowser.open((out / "index.html").as_uri())
            else:
                self.set_busy(False, f"{run}: the sorting failed (see the log below).")
        self.spawn(args, done)

    def show_nips3(self, run, run_file, results=None, head=""):
        """A NiPS3 run's results: its candidates pages (one per chip) opened, the counts in the status line."""
        from .collect import nips3_pages
        pages = nips3_pages(run_file, results=results) or []
        if not pages:
            self.set_busy(False, (f"{head}  No NiPS3 candidates page was written (see analysis_log.txt in "
                                  f"{Path(results) if results else self.local / 'results' / run}).").strip())
            return
        parts = []
        for pg in pages:
            try:
                d = json.loads(next(pg.parent.glob("*_nips3.json")).read_text(encoding="utf-8"))
                n = d.get("counts", {})
                t = (d.get("targets_100x") or {}).get("n")
                parts.append(f"{pg.parent.name}: " + (", ".join(f"{v} {k}" for k, v in n.items() if v) or "no candidates")
                             + (f", {t} with 100x pictures" if t is not None else ""))
            except (OSError, ValueError, StopIteration):
                parts.append(pg.parent.name)
        self.set_busy(False, (f"{head}  NiPS3 candidates: " + "; ".join(parts) + f".  Results: {pages[0].parent.parent}").strip())
        for pg in pages:
            webbrowser.open(pg.as_uri())

    def sorted_dir(self, run, results=None):
        return (Path(results) if results else self.local / "results" / run) / "sorted"

    def copy_sorted(self, src, dst):
        def work():
            import shutil
            try:
                shutil.copytree(str(src), str(dst), dirs_exist_ok=True)
                self.log(f"sorted results copied to {dst}")
            except Exception as e:
                self.log(f"sorted results NOT copied to {dst} ({type(e).__name__}: {e})")
        threading.Thread(target=work, daemon=True).start()

    def sort_again(self):
        c = self.criteria()
        run = self.v["run"].get()
        if c is None or self.busy or not run:
            return
        from .collect import nips3_pages
        if nips3_pages(self.runs.get(run, run)) is not None:
            messagebox.showinfo("Glovebox flake scanner", f"{run} is a NiPS3 scan: it is not sorted.  Its candidates page has its own "
                                "layer and area filters; the Layers / Terrace area boxes choose which flakes get 100x pictures "
                                "during a scan.  Opening its page.", parent=self.root)
            return self.show_nips3(run, self.runs.get(run, run))
        self.log(f"==== sort again {run}: {c.describe()}")
        self.sort(run, c, f"Sorting {run} again ...")

    def open_results(self):
        run = self.v["run"].get()
        from .collect import nips3_pages
        if run and nips3_pages(self.runs.get(run, run)) is not None:
            return self.show_nips3(run, self.runs.get(run, run))
        p = self.sorted_dir(run) / "index.html"
        if run and p.is_file():
            webbrowser.open(p.as_uri())
        else:
            messagebox.showinfo("Glovebox flake scanner", f"{run or 'No scan'} has not been sorted yet: \"Sort again with the values above\" makes its page.",
                                parent=self.root)

    def check(self):
        if self.busy:
            return
        self.log("==== hardware check (nothing moves)")
        self.set_busy(True, "Checking the hardware (nothing moves) ...")
        self.spawn(["flakeid.scope.hw.check", "--settings", self.settings_file],
                   lambda code: self.set_busy(False, "Hardware check passed." if code == 0 else "Hardware check FAILED: see the log below (is Olympus Stream closed?)."))

    # ---- live view, setup and calibration (each its own process, as the scan; one at a time)
    def run_tool(self, what, args, confirm=None, done_ok="done", done_fail="FAILED: see the log below"):
        """python -m <args> as a job of this window (its output in the log); confirm: text of a message that must be
        answered OK first (the tools that move the microscope).  The settings are read again when it ends (the
        calibrations write into them)."""
        if self.busy:
            messagebox.showinfo("Glovebox flake scanner", "Another job is running: wait for it to end.", parent=self.root)
            return
        if confirm and not messagebox.askokcancel(what, "Close Olympus Stream first.\n\n" + confirm, icon="warning", parent=self.root):
            return
        self.log(f"==== {what}")
        self.set_busy(True, f"{what}: running (its window, if it has one, is open) ...")

        def then(code):
            self.reload_settings()
            self.set_busy(False, f"{what}: {done_ok}." if code == 0 else f"{what}: {done_fail}.")
            if getattr(self, "setup_w", None) is not None and self.setup_w.winfo_exists():
                self.fill_setup_status()
        self.spawn(args, then)

    def reload_settings(self):
        from ..scope.settings import load
        try:
            self.s = load(self.settings_file if Path(self.settings_file).is_file() else None,
                          **({} if Path(self.settings_file).is_file() else {"hardware": "bx53m"}))
        except Exception as e:
            self.log(f"(settings not read again: {type(e).__name__}: {e})")

    def live(self):
        self.run_tool("Live view", ["flakeid.gscan.live", "--settings", self.settings_file], done_ok="closed",
                      done_fail="ended with an error (see the log below; is Olympus Stream closed?)")

    def calibration_status(self):
        """{step: one line on what is set now} for the setup window."""
        s, out = self.s, {}
        try:
            from ..scope.hw.zcal import CAL_FILE, load_cal
            c = load_cal() or {}
            foc = c.get("focus") or {}
            have = sorted(foc, key=lambda n: float(str(n).rstrip("x") or 0))
            miss = [n for n in (s.objective_positions or {}) if n not in foc]
            out["zcal"] = ((f"saved {time.strftime('%Y-%m-%d', time.localtime(os.path.getmtime(CAL_FILE)))} for "
                            + ", ".join(have) + (f"; not yet for {', '.join(miss)} (the tightest limit applies with those in)" if miss else ""))
                           if foc else "NOT DONE: the focus has no safety limit")
        except Exception as e:
            out["zcal"] = f"not read ({e})"
        M = [[float(v) for v in r] for r in (s.M or ())]
        default = M and abs(M[0][0] + 0.5857) < 1e-4 and abs(M[1][1] + 0.5857) < 1e-4 and M[0][1] == 0 and M[1][0] == 0
        um = abs(M[0][0] * M[1][1] - M[0][1] * M[1][0]) ** 0.5 if M else 0.0
        out["M"] = ("the default (Olympus Stream's 0.5857 um per pixel, orientation guessed): not measured" if default
                    else f"{um:.4f} um per pixel, M = {M}")
        out["offset100"] = (f"offset {list(s.offset_100x_um)} um, focus offset {s.focus_offset_um:g} um, ratio {s.ratio_100x:g}")
        f100 = ", ".join(str(e).split("=")[0] + " nm" for e in (s.flat100 or ())) or "none"
        out["flat"] = f"10x: {Path(s.flat10).name if s.flat10 else 'none'}; 100x for: {f100}"
        oo = s.objective_offsets or {}
        dates = sorted({str(d.get("date", "")) for d in oo.values() if isinstance(d, dict)} - {""})
        out["offsets"] = (", ".join(sorted(oo, key=lambda n: float(str(n).rstrip("x") or 0))) + (f" ({dates[-1]})" if dates else "")
                          + ("" if "50x" in oo else "; NO 50x: NiPS3 tiles then assume no XY offset")) if oo else "none measured"
        return out

    def setup_window(self):
        """The setup and calibration steps, in the order a new setup needs them, each with what is set now."""
        if getattr(self, "setup_w", None) is not None and self.setup_w.winfo_exists():
            self.setup_w.lift()
            return
        w = self.setup_w = tk.Toplevel(self.root)
        w.title("Glovebox flake scanner: setup and calibration")
        w.transient(self.root)
        f = ttk.Frame(w, padding=14)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Setup and calibration", font=("Segoe UI", 13, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(f, text="On a new setup, in this order; again when something changed (the step says when).  Before a step, put the "
                          "right objective in and focus with \"Live view...\" in the main window.  Only one thing uses the microscope "
                          "at a time.",
                  foreground="#9a96b8", wraplength=760, justify="left").grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 8))
        self.setup_btns, self.setup_status = [], {}
        sf = self.settings_file
        r = [2]

        def step(key, title, text, button, command, options=None):
            ttk.Separator(f).grid(row=r[0], column=0, columnspan=3, sticky="ew", pady=6)
            ttk.Label(f, text=title, font=("Segoe UI", 11, "bold")).grid(row=r[0] + 1, column=0, sticky="w")
            b = ttk.Button(f, text=button, width=34, command=command)
            b.grid(row=r[0] + 1, column=2, rowspan=2, sticky="ne", padx=(12, 0))
            self.setup_btns.append(b)
            ttk.Label(f, text=text, wraplength=560, justify="left").grid(row=r[0] + 2, column=0, columnspan=2, sticky="w")
            row = r[0] + 3
            if options is not None:
                box = ttk.Frame(f)
                box.grid(row=row, column=0, columnspan=2, sticky="w", pady=(2, 0))
                options(box)
                row += 1
            if key:
                lab = ttk.Label(f, text="", foreground="#9a96b8", wraplength=740, justify="left")
                lab.grid(row=row, column=0, columnspan=3, sticky="w", pady=(2, 0))
                self.setup_status[key] = lab
                row += 1
            r[0] = row

        step("zcal", "1. Focus limit",
             "Where each objective is in focus, and from that the limit the motorised focus never passes (so the stage cannot be "
             "driven into an objective).  The manual focus wheel must be at its stop.  In its window you move Z yourself with "
             "its buttons, lowest magnification first, save each objective's focus, then \"Write the limit\".  Again whenever "
             "the manual focus was moved or the samples sit higher.",
             "Calibrate the focus limit", lambda: self.run_tool("Focus limit calibration", ["flakeid.scope.hw.zcal", "--settings", sf],
                                                                  done_ok="window closed"))
        self.v["cal_step"] = tk.StringVar(value="150")

        def m_opts(b):
            ttk.Label(b, text="Step").pack(side="left")
            ttk.Entry(b, textvariable=self.v["cal_step"], width=6).pack(side="left", padx=4)
            ttk.Label(b, text="µm (a quarter of the field or less: 150 at 10x)").pack(side="left")

        def do_m():
            st = self.v["cal_step"].get().strip() or "150"
            self.run_tool("Pixel to stage calibration (M)", ["flakeid.scope.hw.calibrate", "--settings", sf, "--write", "--yes", "--step", st],
                          confirm=f"THE STAGE WILL MOVE by {st} um in +X and back, then in +Y and back, three times.  The focus is "
                                  "not touched.\n\nThe 10x objective is in, in focus on something with detail (flakes, a scratch; not "
                                  "bare substrate), and nothing is in the way.",
                          done_ok="M measured and written into the settings (the log shows it)",
                          done_fail="not written: see the log below")
        step("M", "2. Pixel → stage matrix (M)",
             "The 10x camera pixel to stage um matrix: with a wrong one the tiles do not join and chip edges are not found.",
             "Measure M (moves the stage)", do_m, m_opts)
        step("offset100", "3. 10x → 100x offset",
             "Where the 100x objective looks against the 10x one (XY and focus) and their pixel ratio: the 100x pictures land on "
             "the flakes with it.  Start with the 10x in, in focus, on small sharp details (a few small flakes).",
             "Measure (moves focus, nosepiece)",
             lambda: self.run_tool("10x to 100x offset", ["flakeid.scope.hw.offset100", "--settings", sf, "--write", "--yes", "--out",
                                                           str(self.local / time.strftime("offset100_%Y%m%d_%H%M%S"))],
                                   confirm="THE FOCUS WILL MOVE AND THE NOSEPIECE WILL TURN to 100x and back (the focus is lowered "
                                           "20 um below the expected 100x focus before the turn).\n\nThe 10x objective is in, in "
                                           "focus, on small sharp details near the middle of the picture.",
                                   done_ok="measured and written into the settings (the log shows it)", done_fail="not written: see the log below"))
        self.v["flat_obj"] = tk.StringVar(value="10x")
        self.v["flat_oxide"] = tk.StringVar(value="285")

        def flat_opts(b):
            ttk.Label(b, text="Objective").pack(side="left")
            ttk.Combobox(b, textvariable=self.v["flat_obj"], values=("10x", "100x"), width=6, state="readonly").pack(side="left", padx=4)
            ttk.Label(b, text="   oxide").pack(side="left")
            ttk.Entry(b, textvariable=self.v["flat_oxide"], width=6).pack(side="left", padx=4)
            ttk.Label(b, text="nm").pack(side="left")

        def do_flat():
            o, ox = self.v["flat_obj"].get(), self.v["flat_oxide"].get().strip() or "285"
            try:
                float(ox)
            except ValueError:
                messagebox.showerror("Flat field", f"Oxide: \"{ox}\" is not a number", parent=w)
                return
            self.run_tool(f"Flat field {o}", ["flakeid.scope.hw.flatfield", "--settings", sf, "--objective", o, "--oxide", ox, "--use", "--yes"],
                          confirm=f"THE STAGE WILL MOVE over a grid of up to {'+-3 fields' if o == '100x' else '800 um'} around here, then "
                                  "the lamp is switched off for the dark frames and on again.\n\nThe "
                                  f"{o} objective is in, in focus, on a clean area of a bare chip ({ox} nm oxide, no flakes, no tape "
                                  "residue), with the light path as for scans (aperture, filters).",
                          done_ok="flat field made and put in the settings", done_fail="not made: see the log below")
        step("flat", "4. Flat fields",
             "The uneven illumination of each objective, from a bare chip: the 10x one for the scans, the 100x one per oxide for the "
             "pictures.  Again when the lamp, the aperture or a filter changed.",
             "Take a flat field (moves the stage)", do_flat, flat_opts)
        self.v["off_ref"] = tk.StringVar(value="10x")

        def off_opts(b):
            ttk.Label(b, text="Reference objective (start with it in)").pack(side="left")
            ttk.Combobox(b, textvariable=self.v["off_ref"], values=("10x", "100x", "50x", "5x"), width=6, state="readonly").pack(side="left", padx=4)
        step("offsets", "5. Objective offsets (50x for NiPS3)",
             "XY, focus and pixel size of every objective against the reference: the NiPS3 scan's 50x tiles use them.  Start on a "
             "small, sharp feature with the reference objective in and focused; the job's own window guides the rest (it turns "
             "the nosepiece; not yet tried much on this microscope).",
             "Measure the offsets",
             lambda: self.run_tool("Objective offsets", ["flakeid.scope", "--settings", sf, "--mode", "offsets",
                                                          "--set", f"offsets_reference={self.v['off_ref'].get()}"],
                                   done_ok="window closed (the offsets are in the settings if you agreed to them)"),
             off_opts)
        step(None, "Other jobs (the original program)",
             "Re-image a chip scanned before, remeasure flake coordinates, device photos, a 10x scan only, chips found by their "
             "edges, scale bar calibration: the original program's start screen.",
             "Open the original program",
             lambda: self.run_tool("Original program", ["flakeid.scope", "--settings", sf], done_ok="closed"))
        ttk.Button(f, text="Close", width=10, command=w.destroy).grid(row=r[0] + 1, column=2, sticky="e", pady=(12, 0))
        self.fill_setup_status()
        self.set_busy(self.busy)                        # (its buttons as the main window's: off while a job runs)

    def fill_setup_status(self):
        st = self.calibration_status()
        for k, lab in getattr(self, "setup_status", {}).items():
            if lab.winfo_exists():
                lab.configure(text="Now: " + st.get(k, ""))

    def close(self):
        if self.busy and self.proc is not None and self.proc.poll() is None:
            if not messagebox.askokcancel("Glovebox flake scanner", "A job is still running.  Closing this window does not stop it (use its own "
                                          "Stop button); its pictures will not be sorted automatically.  Close anyway?", parent=self.root):
                return
        self.root.destroy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", default=str(ROOT / "scan_settings.json"))
    a = ap.parse_args(argv)
    App(a.settings).root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
