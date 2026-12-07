# Changelog

Notable changes to FlakeIdentifier. The scan program's version is shown in its window and logs (`py-YYYY-MM-DD<letter>`).

## Unreleased

- First public version.
- NiPS3 (glovebox BX53M, 2026-11-23): material "NiPS3 (50x scan)" in the piece dialog. The piece's outline and
  10x focus points as usual, then the `nips3_objective` (50x) is turned in, its own focus points measured
  (`scan_focus_per_cm2`, `af_scan`; unknown focus offset: a wide search at the first point), and the tiles taken with
  it at `scan_overlap` (5 %), moved by the objective's XY offset (`objective_offsets` from "Objective offsets", else
  0); the 10x is turned back in afterwards. Then 100x pictures of the flakes with a connected 1-3L terrace of
  `nips3_target_min_um2` or more (`nips3_100x`, at most `nips3_max_targets` per piece); a run is all NiPS3 or none. The analysis is
  `python -m flakeid.nips3` (follows the run): flat field from the scan's own tiles, contrast to a fitted substrate,
  1-4 layer regions from the green contrast steps in `profiles/nips3_layers.json` (PROVISIONAL until measured),
  duplicates from overlapping tiles merged, a candidates page per piece with crops, layer areas and 10x / 100x
  stage positions.
- NiPS3 for large chips (2026-12-03): the 50x tiles written losslessly compressed (`tile_compression` "zlib", 68 %
  of the size); `nips3_keep_raw` ("all" / "candidates" / "targets": raw frames of tiles without candidates deleted as
  they are analysed, ~1.5 GB per cm2 kept instead of ~17); the piece's flat field saved beside its tiles
  (`nips3_flat.npz`) for a re-analysis; a focus check every `scan_refocus_every` (150) 50x tiles that the remaining
  tiles follow; a chip map (`chip_map.jpg`, on the candidates page) to find the flakes again; half-size tile pictures;
  one 100x picture per place (flakes within 30 um share it); 100x pictures matched by position when an old run is
  analysed again; the NiPS3 page at the top of the piece's folder in the copy on the share; a job named on the
  command line (`--mode`) runs once (it was started again after each finish); the chip file's `focus_plane` is the
  10x one again; a measured objective pixel that is not square (> 3 %) is not used (the 50x one was 10 % off in Y and
  left 8 um gaps between rows, 20261123_run_2).
- NiPS3 terraces (2026-12-03, after 20261203_2 read 580 regions as 1L and none was a monolayer at 100x): pinholes
  in a terrace filled before it is measured (each pixel is classified alone, so noise perforated real flakes);
  terraces narrower than 1.8 um (1L) / 1.5 um (2L-4L) dropped (blurred rims of thicker flakes, gaps between them,
  slivers); a 1L terrace also needs 80 % of its pixels nearest to 1L and a convex shape (area / hull >= 0.8: residue
  haze is ragged). A region whose 1L terraces are all under 2.8 um wide is "1L?" (`l1` "maybe"; labelled by its
  thicker layers if it has them), counted apart and imaged at 100x after the 2L / 3L flakes. Checked: the user's
  reference monolayer stays 1L (16.9 / 13.5 / 84.3 um2); planted 1L squares of 3 um and up are found (1L or 1L?)
  with the calibrated colour and with this chip's colour shift; 20261203_1 71 -> 17 candidates, 20261203_2 697 ->
  182. `--no-filter` gives the old behaviour. A re-analysis skips tiles whose raw frame `--keep-raw` deleted (their
  position kept for the chip map).
- 5x pictures (2026-12-03, `overview_5x`, default "nips3"): after the 100x pictures the nosepiece turns to the 5x
  once and takes a colour picture around every flake imaged at 100x (flakes within the middle 60 % of a 5x field
  share one; the 10x focus surface + the 5x focus offset from `objective_offsets`, no autofocus; ~3 s a picture),
  then the 10x is turned back in. `<piece>_5x/` with an index of each flake's pixel; the analysis circles and
  numbers the flakes on them for the page. The NiPS3 page has two tabs: "Good flakes" (a connected 2L / 3L /
  confident-1L terrace of at least 15 um2, `--good-min-um2`, largest first, with the 100x, 5x and 50x pictures) and
  "All candidates" (every region and 100x picture, as before). Both tabs show the same card (100x picture large,
  the 5x and the 50x crop beside it, the 50x crop's layer outlines on a click; `index.html#all` opens the second
  tab). The 100x list puts the good flakes first, largest first (it took the fewest layers first, so a small chip
  limit could leave a large good flake out for small 1L / 2L regions).
- Stream-style pictures (2026-12-03, `stream_pictures`, on for the BX53M): beside each 100x colour picture and 5x
  picture a copy as Olympus Stream saves its pictures (`<file>_stream.png`, `flakeid.scope.stream_look`): turned 180
  deg as Stream shows the camera (`stream_rotate_180`), the yellow "Magnification: 63 x" label (objective x 0.63) and
  the boxed scale bar of Stream's size and lengths (10 um at 100x, 200 um at 5x), measured on Stream's own pictures;
  nothing else drawn on it (as Stream saves it). The NiPS3 page's 100x and 5x pictures are labelled the same way (its
  5x pictures also have the flakes circled and numbered) (they had a plain 20 / 500 um line). The plain
  pictures are unchanged (the analysis reads them).
- Time left (2026-12-03): the scan window's status line shows the tiles' time left and clock time ("about 4 h 12 min
  left of the tiles (done about 18:40)"), for NiPS3 also the analysis' count and when its results are expected; the
  50x focus points their count and time left; the wait for a NiPS3 target list the analysis' count, time left and a
  bar. The wait for a NiPS3 target list gives up only after `targets_wait_s` without analysis progress (it gave up
  an hour after the last tile, whatever the analysis was doing: a large chip's analysis can take longer).
- NiPS3 in the glovebox scanner (`run_scanner.bat`, 2026-11-30): material "nips3" with Layers (1-4), Terrace area and
  100x pictures per chip in place of the thickness / size / cleanliness / glue boxes; the scan is the NiPS3 scan
  above, and its candidates pages open at the end (NiPS3 scans are not sorted). The 100x targets' layer range is
  the new setting `nips3_target_layers` (default 1-3, as before; `python -m flakeid.nips3 --layers MIN MAX`), from
  each layer's largest connected terrace (new candidate fields `t1L_um2` .. `t4L_um2`).
- The glovebox scanner as the one window for the BX53M (2026-11-30): *Live view...* (`flakeid.gscan.live`: the
  original live view plus buttons that turn the nosepiece as a scan does; no job window of its own) and *Setup and calibration...*:
  focus limit (`hw.zcal`), `M` (`hw.calibrate`), 10x -> 100x offset (`hw.offset100`), flat fields
  (`hw.flatfield`), objective offsets (`--mode offsets`) and the original program's start screen, each with what is
  set now and, for those that move the microscope, a confirmation first.
- Tiles' colour.jpg rendered from the raw frame by the tile writer (`tile_colour` "raw", the default) instead of
  the camera's own colour picture (1.28 s of the 2.1 s per tile on 2026-11-20); "camera" restores the old way.
- Disk space checked before each piece's tiles (asked when short) and every 50 tiles (`min_free_gb`, 3 GB).
