"""Plots of the M2 prototype results: the calibration check (from the comparison run, ``run_prototype.py
--comparison``) and the Cell 6 curves (from the production run, ``run_prototype.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cosaxs_helpers as ch
from run_prototype import GC_L_REFERENCE, SRM_REFERENCE

HERE = Path(__file__).resolve().parent
OUT = HERE / "work" / "output"
COMPARISON = HERE / "work" / "output_comparison"
B1, B2, B3, TXT2, GRID = "#257de0", "#f47230", "#2a9d63", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def main() -> None:
    ch.argument_parser(__doc__).parse_args()
    d = np.load(OUT / "summary.npy", allow_pickle=True).item()
    summary = json.loads((COMPARISON / "summary.json").read_text())
    cal = np.load(COMPARISON / "summary.npy", allow_pickle=True).item()["calibration"]
    srm_sf = cal["srm"][0]
    gc_ref = np.genfromtxt(GC_L_REFERENCE, skip_header=42, delimiter="\t")
    srm_ref = np.genfromtxt(SRM_REFERENCE, delimiter="\t")
    # references to 1/nm and 1/(m sr)
    gq, gi = gc_ref[:, 0] * 10, gc_ref[:, 1] * 100
    sq, si = srm_ref[:, 0] * 10, srm_ref[:, 1]

    fig, ax = plt.subplots(2, 1, figsize=(7, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.08})
    srm = cal["srm_curve"]
    gcl = cal["gcl_on_srm_scale"]
    ax[0].loglog(sq, si, "-", color=TXT2, lw=1.2, label="SRM 3600, certified")
    ax[0].loglog(srm["q_1_per_nm"], srm["I"] * srm_sf, ".", ms=3, color=B1, label="SRM 3600, CoSAXS (P2a, coin-cell geometry)")
    ax[0].loglog(gq, gi, "--", color=TXT2, lw=1.2, label="GC L, APS reference")
    ax[0].loglog(gcl["q_1_per_nm"], gcl["I"], ".", ms=3, color=B2, label="GC L, CoSAXS on the SRM 3600 scale (P3, Risse)")
    ax[0].set_ylabel("dΣ/dΩ (1/(m sr))")
    ax[0].set_title(f"Absolute scale: SRM 3600 primary, GC L check; GC L / SRM 3600 scale factor = {summary['gcl_over_srm_scale']:.3f}",
                    loc="left", fontsize=9)
    ax[0].legend(fontsize=7.5, loc="lower left")
    for c, (q, i), (rq, ri), lab in ((B1, (srm["q_1_per_nm"], srm["I"] * srm_sf), (sq, si), "SRM 3600"),
                                    (B2, (gcl["q_1_per_nm"], gcl["I"]), (gq, gi), "GC L")):
        sel = (q > rq.min()) & (q < rq.max())
        ax[1].semilogx(q[sel], i[sel] / np.interp(q[sel], rq, ri), ".", ms=3, color=c, label=lab)
    ax[1].axhline(1, color=TXT2, lw=0.8)
    for lo, hi, c in ((0.2, 2.0, B1), (0.12, 2.0, B2)):
        ax[1].axvspan(lo, hi, color=c, alpha=0.06)
    ax[1].set_ylim(0.85, 1.15)
    ax[1].set_ylabel("measured / reference")
    ax[1].set_xlabel("q (1/nm)")
    ax[1].legend(fontsize=7.5, loc="upper left", ncol=2)
    fig.savefig(OUT / "calibration_check.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    colours = plt.cm.viridis(np.linspace(0, 0.85, len(d["results"])))
    for r, c in zip(d["results"], colours):
        for det, mk in (("saxs", "."), ("waxs", ".")):
            cur = r[det]
            pos = cur["I"] > 0
            ax.loglog(cur["q_1_per_nm"][pos], cur["I"][pos], mk, ms=2, color=c,
                      label=f"frame {r['frame']}" if det == "saxs" else None)
    ax.set_xlabel("q (1/nm)")
    ax.set_ylabel("(dΣ/dΩ) · d  (1/sr)")
    ax.set_title("Cell 6, run '4-sod-800', scan 138261: content minus dry empty cell, 0.1 s frames (SAXS + WAXS)",
                 loc="left", fontsize=9)
    ax.legend(fontsize=7.5)
    fig.savefig(OUT / "cell6_frames.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("written", OUT / "calibration_check.png", OUT / "cell6_frames.png")


if __name__ == "__main__":
    main()
