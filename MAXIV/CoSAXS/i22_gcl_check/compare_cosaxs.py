"""GC L against the same reference curve at CoSAXS and at I22, each with its own scale-only fit over 0.12-2.0 1/nm."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COSAXS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COSAXS))
sys.path.insert(0, str(COSAXS / "i22_gcl_check"))
import cosaxs_helpers as ch  # noqa: E402
from analyse_gc import BANDS, HERE, analyse  # noqa: E402
from diagnostics import references  # noqa: E402


def own_scale_ratio(q, intensity, ref_q, ref_i, lo=0.12, hi=2.0):
    ok = np.isfinite(intensity) & (intensity > 0) & (q >= ref_q.min()) & (q <= ref_q.max())
    ref = np.full_like(q, np.nan)
    ref[ok] = np.interp(q[ok], ref_q, ref_i)
    x = intensity / ref
    sel = ok & (q >= lo) & (q <= hi)
    a = np.sum(x[sel]) / np.sum(x[sel] ** 2)  # relative least squares, scale only
    return ok, a * x


def main() -> None:
    ch.argument_parser(__doc__).parse_args()
    rq, ri = references()["gcl"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axvspan(0.12, 2.0, color="0.92", zorder=0)
    bands = {}
    for out, label, style in (
            ("output", "CoSAXS GC L (18 keV, Risse position), provisional 13 mm offset",
             dict(color="C3", lw=1.2)),
            ("output_risse_shift_from_ceo2", "CoSAXS, Risse offset from CeO2 (16.5 mm)",
             dict(color="C3", lw=0.7, ls="--")),
            ("output_ring_distances", "CoSAXS, SAXS distance from day-two AgBeh (+71 mm)",
             dict(color="C1", lw=1.2))):
        cal = np.load(COSAXS / "work" / out / "summary.npy", allow_pickle=True).item()["calibration"]
        cq, ci = cal["gcl_on_srm_scale"]["q_1_per_nm"], cal["gcl_on_srm_scale"]["I"]
        c_ok, c_ratio = own_scale_ratio(cq, ci, rq, ri)
        ax.semilogx(cq[c_ok], c_ratio[c_ok], label=label, **style)
        bands[f"cosaxs_{out}"] = {f"{lo}-{hi}": float(np.nanmedian(c_ratio[c_ok & (cq >= lo) & (cq < hi)]))
                                  if np.any(c_ok & (cq >= lo) & (cq < hi)) else None for lo, hi in BANDS}
    for tag, style in (("baseline", dict(color="C0", lw=1.2)), ("bg_k0", dict(color="C0", lw=0.6, ls=":")),
                       ("bg_k1p5", dict(color="C0", lw=0.6, ls="--"))):
        r = analyse(tag)
        q, ok, *_ = r["_plot"]
        z = np.load(HERE / f"gc_{tag}.npz")
        i_ok, i_ratio = own_scale_ratio(q, z["gc_I"], rq, ri)
        label = {"baseline": "I22 GC L (14 keV), empty-furnace background",
                 "bg_k0": "I22, no background", "bg_k1p5": "I22, background x 1.5"}[tag]
        ax.semilogx(q[i_ok], i_ratio[i_ok], label=label, **style)
        bands[f"i22_{tag}"] = {f"{lo}-{hi}": float(np.nanmedian(i_ratio[i_ok & (q >= lo) & (q < hi)]))
                               if np.any(i_ok & (q >= lo) & (q < hi)) else None for lo, hi in BANDS}
    ax.axhline(1, color="k", lw=0.5)
    ax.set_ylim(0.85, 1.15)
    ax.set_xlabel("q (1/nm)")
    ax.set_ylabel("measured / GC L reference (own scale)")
    ax.set_title("Same GC L reference curve, two instruments (grey: fit range)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "gcl_cosaxs_vs_i22.png", dpi=130)
    (HERE / "gcl_cosaxs_vs_i22.json").write_text(json.dumps(bands, indent=1))
    for k, v in bands.items():
        print(f"{k:38s}", " ".join(f"{x:.3f}" if x else "  -  " for x in v.values()))


if __name__ == "__main__":
    main()
