"""The silver behenate d-spacing of each day, measured on WAXS (outstanding issue: the day-two SAXS distance).

The day-two AgBeh (138044, Risse position, another batch than day one's) puts the SAXS distance 71 mm beyond the
provisional value, while CeO2 on WAXS gives the Risse offset the maintainer expects (>= 16.4 mm). Either the day-two
batch has a d-spacing about 1.6 % smaller, or the SAXS geometry differs. The 00l orders n >= 2 of silver behenate
also fall on the WAXS detector, whose q scale at each position is fixed here by that position's own WAXS calibrant
(LaB6 at the coin-cell position, CeO2 at the Risse position). The fitted d001 of each day's specimen then does not
depend on the SAXS geometry at all.

Same fitting as ring_check.py: summed frames, independent untilted q, Gaussian on a linear background per order.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cosaxs_helpers as ch
from ring_check import AGBH_D, CEO2_A, LAB6_A, fit_ring, peak, summed_image

HERE = Path(__file__).resolve().parent
OUT = HERE / "work" / "agbeh_waxs_check"
PONI_WAXS = 0.43918
# WAXS distance of each position from its own calibrant (ring_check.py): LaB6 0.4391 m, CeO2 0.4557 m.
WAXS_RINGS = ch.Variant("waxs_rings", risse_offsets_m=(("saxs", 0.013), ("waxs", 0.4557 - PONI_WAXS)),
                        coin_offsets_m=(("saxs", 0.0), ("waxs", 0.4391 - PONI_WAXS)))
ORDERS = range(2, 11)
MEASUREMENTS = {
    # name: (subdir, scan, position, {label: expected q in 1/nm} for the calibrant check, or None for AgBeh)
    "LaB6 133760 (day one, coin)": ("day_one", 133760, "coin",
                                    {hkl: 2 * np.pi * np.sqrt(s) / LAB6_A for hkl, s in
                                     (("100", 1), ("110", 2), ("111", 3), ("200", 4))}),
    "AgBh 133766 (day one, coin)": ("day_one", 133766, "coin", None),
    "CeO2 138039 (day two, Risse)": ("", 138039, "risse",
                                     {hkl: 2 * np.pi * np.sqrt(s) / CEO2_A for hkl, s in (("111", 3), ("200", 4))}),
    "AgBeh 138044 (day two, Risse)": ("", 138044, "risse", None),
}


def main() -> None:
    ch.argument_parser(__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    prep = ch.prepare(HERE / "work", variant=WAXS_RINGS, labels=[])
    with h5py.File(prep.masks["waxs"], "r") as f:
        static_mask = f["entry/mask/mask"][()].astype(bool)
    results = {}
    fig, axes = plt.subplots(len(MEASUREMENTS), 1, figsize=(9, 2.6 * len(MEASUREMENTS)))
    for ax, (name, (subdir, scan, position, reflections)) in zip(axes, MEASUREMENTS.items()):
        frame = prep.frames[f"waxs_{position}"]
        image, bad = summed_image(subdir, scan, "waxs")
        mask = static_mask | bad
        q = ch.independent_geometry(frame, ch.SHAPES["waxs"])["q"][~mask]
        img = image[~mask]
        agbeh = reflections is None
        expected = {f"{n:03d}": 2 * np.pi * n / AGBH_D for n in ORDERS} if agbeh else reflections
        rows = {}
        shift = 1.0
        if agbeh:
            # Pass 1, orders 3-6 in +-4 % windows (wide enough for a 2 % offset, clear of the neighbouring orders):
            # a common factor. Pass 2 fits every order in a +-1.5 % window around q0 times that factor, which keeps
            # the high orders off the broad features near 10 and 13.5 1/nm.
            first = [fit_ring(q, img, 2 * np.pi * n / AGBH_D, half_width=0.04 * 2 * np.pi * n / AGBH_D)
                     for n in (3, 4, 5, 6)]
            ratios = [f["q_fit"] / (2 * np.pi * n / AGBH_D) for f, n in zip(first, (3, 4, 5, 6)) if f is not None]
            shift = float(np.median(ratios))
        for label, q0 in expected.items():
            centre, half_width = (shift * q0, 0.015 * q0) if agbeh else (q0, 0.04 * q0)
            fit = fit_ring(q, img, centre, half_width=half_width)
            if fit is None or abs(fit["q_fit"] - centre) > 0.75 * half_width:
                continue
            rows[label] = {"q_expected": q0, "q_fit": fit["q_fit"], "q_sigma": fit["q_sigma"],
                           "relative_residual": fit["q_fit"] / q0 - 1}
            if agbeh:
                n = int(label)
                rows[label]["d001_nm"] = 2 * np.pi * n / fit["q_fit"]
            ax.plot(fit["x"], fit["y"], ".", ms=2, color="#257de0")
            xx = np.linspace(fit["x"].min(), fit["x"].max(), 200)
            ax.plot(xx, peak(xx, *fit["p"]), "-", lw=0.8, color="#f47230")
            ax.axvline(q0, color="#666666", lw=0.6, ls="--")
        residuals = np.array([r["relative_residual"] for r in rows.values()])
        summary = {"scan": scan, "position": position, "waxs_distance_m": frame["det_z"], "reflections": rows,
                   "mean_relative_residual": float(residuals.mean()) if rows else None,
                   "spread_relative_residual": float(residuals.std()) if len(rows) > 1 else None}
        if agbeh and rows:
            d = np.array([r["d001_nm"] for r in rows.values()])
            summary |= {"d001_nm_mean": float(d.mean()), "d001_nm_sd": float(d.std(ddof=1)) if d.size > 1 else None,
                        "d001_vs_huang1993": float(d.mean() / AGBH_D - 1)}
        results[name] = summary
        ax.set_yscale("log")
        ax.set_xlim(min(expected.values()) * 0.9, max(expected.values()) * 1.05)
        ax.set_title(f"{name}: WAXS, L = {frame['det_z']:.4f} m; mean residual "
                     f"{100 * summary['mean_relative_residual']:+.3f} % over {len(rows)} peaks", fontsize=9)
        ax.set_xlabel("q (1/nm)", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "agbeh_waxs_check.png", dpi=130)
    (OUT / "agbeh_waxs_check.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, r in results.items():
        line = f"{name:32s} L_WAXS = {r['waxs_distance_m']:.4f} m, {len(r['reflections'])} peaks, mean residual "
        line += "n/a" if r["mean_relative_residual"] is None else f"{100 * r['mean_relative_residual']:+.3f} %"
        if "d001_nm_mean" in r:
            line += f"; d001 = {r['d001_nm_mean']:.4f} nm ({100 * r['d001_vs_huang1993']:+.2f} % vs 5.8380)"
        print(line)
        for label, row in r["reflections"].items():
            print(f"    {label}: {row['q_fit']:.4f} vs {row['q_expected']:.4f} 1/nm ({100 * row['relative_residual']:+.3f} %)")


if __name__ == "__main__":
    main()
