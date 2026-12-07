"""The glovebox scanner's live view, in its own process (as a scan job): look at the chip, move the stage and the focus,
and turn the nosepiece - e.g. the right objective in and focused before a calibration (the nosepiece has no hand
switch).

    python -m flakeid.gscan.live --settings scan_settings.json

The view is the original program's (flakeid.scope.ui.LiveView: stage arrows, focus Up / Down, autofocus, exposure);
the objective buttons turn the nosepiece the way a scan does (Scanner.wait_objective: the focus lowered by
nosepiece_retract_um before the 50x / 100x, the light set again after the turn, from 100x to 10x the focus moved by
focus_offset_um), and the focus safety limit of the objective in place holds throughout.  Closing it frees the
microscope.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", required=True)
    a = ap.parse_args(argv)
    from ..scope import __main__ as M
    from ..scope.settings import load
    # (no end-of-job message or log upload for looking at a chip)
    s = load(a.settings if Path(a.settings).is_file() else None, settings_file=a.settings, notify_min_job_min=1e9,
             log_upload=False)
    if s.hardware == "mm":
        raise SystemExit("the glovebox scanner needs a settings file with \"hardware\": \"bx53m\"")
    os.environ["FLAKEID_RATIO_100X"] = repr(float(s.ratio_100x))
    os.environ["FLAKEID_OFFSET_100X"] = f"{float(s.offset_100x_um[0])!r},{float(s.offset_100x_um[1])!r}"
    M.enable_crash_log()
    other = M.running_instance(s.local_root)
    if other:
        raise SystemExit(f"a scan program is already running (process {other.get('pid')}, since {other.get('started', '?')}): "
                         "close it first")
    M.claim_instance(s.local_root, "glovebox scanner live view")
    from ..scope.microscope import Microscope
    from ..scope.scan import Scanner
    from ..scope.ui import TkUI

    state = dict(started=threading.Event(), ok=False)

    class LiveJob(Scanner):
        def run(self):
            ui = self.ui
            state["started"].set()
            ui.connect_microscope(self)
            self.setup_devices()
            self.DARK = self.s.dark * (self.full_scale() + 1) / 4096.0
            if self.s.set_camera:
                self.apply_camera(self.s.exposure_ms)
            else:
                self.core.setExposure(self.s.exposure_ms)
            self.open_nosepiece()
            self.say("live view: close its window when done (the microscope is then free)")
            ui._ask(lambda done: live_window(ui, self, done))
            state["ok"] = True

    core = M.make_direct_core(s)
    ui = TkUI(title="Glovebox flake scanner: live view", theme=s.ui_theme)
    ui.microscope = Microscope(core, f"{s.hardware} (flakeid.scope.hw)")
    # (no job window: its Stop / Pause / Start screen mean nothing here, and every line it would show goes to the
    # scanner's log anyway (Scanner.say prints).  Hidden; the windows of this job then stand on their own, since a
    # window tied to a hidden one is hidden too.  After an error the job window is shown, to be read.)
    ui.root.withdraw()
    dialog0 = ui._dialog

    def dialog(title):
        w = dialog0(title)
        if ui.root.state() == "withdrawn":
            w.transient("")
            w.deiconify()
        return w
    ui._dialog = dialog

    def watch():                    # (the view closed and the job over, the devices released: the program ends)
        state["started"].wait()
        time.sleep(0.5)
        while ui.job_running:
            time.sleep(0.3)
        ui._post(ui.root.destroy if state["ok"] else ui.root.deiconify)
    threading.Thread(target=watch, daemon=True).start()
    ui.run(LiveJob(core, s, ui))
    return 0 if state["ok"] else 2


def live_window(ui, sc, done):
    """(Tk thread) The live view with the objective buttons; done(None) when closed."""
    from tkinter import messagebox, ttk
    from ..scope.ui import LiveView
    s = sc.s
    w = ui._dialog("Live view")
    lv = LiveView(ui, w, sc, free_z=True, tools=True)
    lv.frame.pack(padx=8, pady=8)
    bar = ttk.Frame(w)
    bar.pack(padx=8, pady=(0, 10), fill="x")
    ttk.Label(bar, text="Objective:").pack(side="left")
    names = sorted((s.objective_positions or {}), key=lambda n: float(str(n).rstrip("x") or 0))
    now = ttk.Label(bar, text="", foreground="#9a96b8")
    btns = []
    state = {"open": True, "turning": False}

    def show_now():
        pos, name = sc.objective()
        now.configure(text=f"in: {name or '?'} (position {pos})" if pos is not None else "in: not known")
        if name:
            lv.set_mag(name)

    def turn(name):
        if state["turning"] or lv.busy():
            return
        if name in ("50x", "100x") and not messagebox.askokcancel(
                "Turn the nosepiece", f"Turn to the {name} objective?  The focus is lowered by "
                f"{float(s.nosepiece_retract_um or 0):g} um first; then focus with the Up / Down buttons or Autofocus.", parent=w):
            return
        state["turning"] = True
        for b in btns:
            b.configure(state="disabled")
        # (as the view's autofocus does: the stream stopped while the program moves things, then started again)
        lv.paused = True
        was_streaming = lv.streaming
        if lv.streaming:
            try:
                sc.stop_sequence()
            except Exception:
                pass
            lv.streaming = False

        def work():
            try:
                sc.wait_objective(name, "Close the window to cancel.")
            except Exception as e:
                sc.say(f"  the nosepiece did not turn: {type(e).__name__}: {e}")
            try:                                    # (the scan's exposures for 10x / 100x; others keep the current one)
                if name in ("10x", "100x"):
                    sc.core.setExposure(float(s.target_exposure_ms if name == "100x" else s.exposure_ms))
            except Exception:
                pass

            def back():
                state["turning"] = False
                if not state["open"]:
                    return
                for b in btns:
                    b.configure(state="normal")
                show_now()
                if was_streaming and lv.running:
                    try:
                        if not sc.core.isSequenceRunning():
                            sc.core.startContinuousSequenceAcquisition(0)
                        lv.streaming = True
                    except Exception:
                        pass
                lv.paused = False
            ui._post(back)
        threading.Thread(target=work, daemon=True, name="nosepiece").start()

    for n in names:
        b = ttk.Button(bar, text=n, width=6, command=lambda n=n: turn(n))
        b.pack(side="left", padx=2)
        btns.append(b)
    now.pack(side="left", padx=(10, 0))

    def close():
        if state["turning"]:
            return
        state["open"] = False
        lv.stop()
        sc.view_scale = 1.0
        try:
            w.destroy()
        except Exception:
            pass
        done(None)
    ttk.Button(bar, text="Close", width=8, command=close).pack(side="right")
    w.protocol("WM_DELETE_WINDOW", close)
    show_now()
    lv.start()


if __name__ == "__main__":
    sys.exit(main())
