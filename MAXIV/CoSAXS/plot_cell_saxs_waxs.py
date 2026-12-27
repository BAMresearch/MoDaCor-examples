"""One cell's corrected SAXS and WAXS curves on one log-log plot (production run, ``run_prototype.py``).

Reads ``work/output/cosaxs_m2_curves.h5`` and plots Cell 6: SAXS and WAXS as MoDaCor corrected them, without any
adjustable factor between the two. One frame is shown with its combined uncertainty as a band; several frames are
averaged, with the frame-to-frame standard error of the mean as the band (the uncertainties shared by all frames,
such as the calibration and the transmission references, do not average down and are not in that band). The intensity is
(dΣ/dΩ)·d in 1/sr, the content of the cell minus the dry empty cell, because the content thickness d comes only in
milestone M3. Also prints the WAXS / SAXS ratio where the two overlap.

Usage: python plot_cell_saxs_waxs.py [frame ...]   (default: every frame in the file, averaged)
"""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cosaxs_helpers as ch

HERE = Path(__file__).resolve().parent
OUT = HERE / "work" / "output"
SAXS_COLOUR, WAXS_COLOUR, TEXT, GRID = "#257de0", "#f47230", "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.edgecolor": "#999999", "xtick.color": TEXT, "ytick.color": TEXT})


def read(group: h5py.Group) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return group["q"][()], group["I"][()], group["uncertainties/combined"][()]


def load(frames: list[int] | None) -> tuple[list[int], dict]:
    """Mean curve per detector over the frames, with its band; one frame keeps its combined uncertainty."""
    with h5py.File(OUT / "cosaxs_m2_curves.h5", "r") as f:
        available = sorted(int(k[len("cell6_frame"):]) for k in f if k.startswith("cell6_frame"))
        frames = frames or available
        curves = {}
        for det in ("saxs", "waxs"):
            data = [read(f[f"cell6_frame{n:04d}"][det]) for n in frames]
            q = data[0][0]
            if any(not np.array_equal(q, d[0]) for d in data):
                raise ValueError(f"{det}: the frames have different q bins")
            stack = np.array([d[1] for d in data])
            if len(frames) == 1:
                curves[det] = (q, stack[0], data[0][2])
                continue
            mean = stack.mean(axis=0)
            sem = stack.std(axis=0, ddof=1) / np.sqrt(len(frames))
            # Frame-to-frame scatter against each frame's own combined uncertainty (about 1 if they agree).
            per_frame = np.median(np.array([d[2] for d in data]), axis=0)
            spread = np.nanmedian(stack.std(axis=0, ddof=1) / per_frame)
            print(f"{det}: frame-to-frame scatter / per-frame combined uncertainty, median {spread:.2f}")
            curves[det] = (q, mean, sem)
    return frames, curves


def main(frames: list[int] | None = None) -> None:
    frames, curves = load(frames)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    # Sample-to-detector distances of the cell: the calibrated distance minus the cell's sample-plane offset.
    dist = {det: ch.RING_DISTANCE_M[(det, "risse")] - ch.SAMPLE_Z_M["cell6"] for det in ("saxs", "waxs")}
    labels = {"saxs": f"SAXS (Eiger, {dist['saxs']:.3f} m)", "waxs": f"WAXS (Pilatus, {dist['waxs']:.3f} m)"}
    omitted = {}
    for det, colour in (("saxs", SAXS_COLOUR), ("waxs", WAXS_COLOUR)):
        q, i, u = curves[det]
        ok = np.isfinite(i) & (i > 0)
        omitted[det] = int((~ok).sum())
        lo = np.clip(i - u, 1e-5, None)
        ax.fill_between(q[ok], lo[ok], (i + u)[ok], color=colour, alpha=0.18, lw=0)
        ax.plot(q[ok], i[ok], "o", ms=2.2, mew=0, color=colour, label=labels[det])
    ax.set_xscale("log")
    ax.set_yscale("log")

    # Where both detectors measure, their ratio tests the joint correction (no adjustable factor).
    (qs, is_, _), (qw, iw, _) = curves["saxs"], curves["waxs"]
    lo_q, hi_q = max(qs.min(), qw.min()), min(qs.max(), qw.max())
    sel = (qw >= lo_q) & (qw <= hi_q) & (iw > 0)
    ratio = iw[sel] / np.interp(qw[sel], qs, is_)
    ax.axvspan(lo_q, hi_q, color="#999999", alpha=0.08, lw=0)
    ax.text(np.sqrt(lo_q * hi_q), 0.97, f"overlap\nWAXS / SAXS = {np.median(ratio):.2f}",
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=TEXT)

    # Al (111) of the cell's 10 µm current collector, directly behind the active material: the dry empty cell has no
    # electrode, so it does not cancel. It sits at its nominal 26.87 1/nm because the cell's sample plane (5.5 mm
    # downstream of the calibrant plane, sample_plane.py) is in the geometry.
    hi = (qw > 20) & (iw > 0)
    k = np.flatnonzero(hi)[np.argmax(iw[hi])]
    ax.annotate(f"Al (111) at {qw[k]:.2f} 1/nm:\ncurrent collector", (qw[k], iw[k]), xytext=(-12, 4),
                textcoords="offset points", ha="right", va="center", fontsize=8, color=TEXT)
    floor = 1e-5
    ax.set_ylim(bottom=floor)
    hidden = [f"{det.upper()} {n}" for det, n in omitted.items() if n]
    if hidden:
        ax.text(0.02, 0.02, "points with I ≤ 0 not shown: " + ", ".join(hidden), transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7.5, color="#666666")
    ax.set_xlabel("q (1/nm)")
    ax.set_ylabel("(dΣ/dΩ) · d  (1/sr)")
    what = (f"frame {frames[0]} (0.1 s)" if len(frames) == 1 else
            f"mean of frames {frames[0]}–{frames[-1]} ({0.1 * len(frames):.1f} s)")
    if len(frames) > 1:
        ax.text(0.02, 0.07, "band: frame-to-frame standard error of the mean;\n"
                "shared calibration and transmission uncertainties not included",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color="#666666")
    ax.set_title(f"Cell 6, scan 138261, {what}: content minus dry empty cell,\n"
                 "absolute scale from NIST SRM 3600, corrected with MoDaCor (M2 prototype)",
                 loc="left", fontsize=9, color=TEXT)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.78), markerscale=2.5)
    tag = f"frame{frames[0]}" if len(frames) == 1 else f"frames{frames[0]}-{frames[-1]}"
    out = OUT / f"cell6_saxs_waxs_{tag}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"written {out}")
    for lo_b, hi_b in ((1.67, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 4.33)):
        b = (qw[sel] >= lo_b) & (qw[sel] < hi_b)
        if b.any():
            print(f"    {lo_b:.2f}-{hi_b:.2f} 1/nm: WAXS / SAXS {np.median(ratio[b]):.3f} ({b.sum()} points)")
    print(f"overlap {lo_q:.2f}-{hi_q:.2f} 1/nm: WAXS / SAXS median {np.median(ratio):.3f}, "
          f"interquartile {np.percentile(ratio, 25):.3f}-{np.percentile(ratio, 75):.3f} ({sel.sum()} points)")
    print(f"points not shown (I <= 0 or not finite): SAXS {omitted['saxs']}, WAXS {omitted['waxs']}")


if __name__ == "__main__":
    parser = ch.argument_parser(__doc__)
    parser.add_argument("frames", type=int, nargs="*",
                        help="the Cell 6 frame numbers to average (0, 1, ...); default: every frame in the curves file")
    main(parser.parse_args().frames or None)
