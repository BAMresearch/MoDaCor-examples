"""Real-ring residuals against the provisional geometry (plan §4, M2 criterion "real-ring residuals recorded").

For each calibrant, the frames are summed, q is computed per pixel from the provisional frame (independent
untilted formulas, ``cosaxs_helpers.independent_geometry``), and each expected reflection is fitted in a narrow q
window with a Gaussian on a linear background. The result per reflection is the relative q residual and the
detector distance it implies if the beam centre and the absence of tilt are right:
L' = L tan(2θ_measured) / tan(2θ_expected). This is a check, not a calibration: tilts, the beam centre and the
lattice values of the uncertified day-two specimens all enter the residual.

Lattice values: silver behenate d001 = 5.8380 nm (Huang et al. 1993, https://doi.org/10.1107/S0021889892009762);
LaB6 a = 0.4156826 nm (NIST SRM 660c certificate); CeO2 a = 0.5411651 nm (NIST SRM 674b certificate). The day-two
CeO2 and AgBeh are not certified specimens; their values are nominal.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cosaxs_helpers as ch

HERE = Path(__file__).resolve().parent
OUT = HERE / "work" / "ring_check"

AGBH_D = 5.8380  # nm
LAB6_A = 0.4156826  # nm
CEO2_A = 0.5411651  # nm
CALIBRANTS = {
    # name: (subdir, scan, detector, position, {reflection label: expected q in 1/nm})
    "AgBh 133766 (day one, coin)": ("day_one", 133766, "saxs", "coin",
                                    {f"{n:03d}": 2 * np.pi * n / AGBH_D for n in (1, 2, 3, 4)}),
    "LaB6 133760 (day one, coin)": ("day_one", 133760, "waxs", "coin",
                                    {hkl: 2 * np.pi * np.sqrt(s) / LAB6_A for hkl, s in
                                     (("100", 1), ("110", 2), ("111", 3), ("200", 4))}),
    "CeO2 138039 (day two, Risse)": ("", 138039, "waxs", "risse",
                                     {hkl: 2 * np.pi * np.sqrt(s) / CEO2_A for hkl, s in
                                      (("111", 3), ("200", 4))}),
    "AgBeh 138044 (day two, Risse)": ("", 138044, "saxs", "risse",
                                      {f"{n:03d}": 2 * np.pi * n / AGBH_D for n in (1, 2, 3, 4)}),
}


def peak(x: np.ndarray, a: float, x0: float, s: float, b0: float, b1: float) -> np.ndarray:
    return a * np.exp(-0.5 * ((x - x0) / s) ** 2) + b0 + b1 * (x - x0)


def summed_image(subdir: str, scan: int, det: str) -> tuple[np.ndarray, np.ndarray]:
    spec = ch.DETECTORS[det]
    total = np.zeros(ch.SHAPES[det])
    bad = np.zeros(ch.SHAPES[det], dtype=bool)
    with h5py.File(ch.scan_path(subdir, scan, spec["file_suffix"]), "r") as f:
        dset = f[spec["data"]]
        for start in range(0, dset.shape[0], 10):
            block = dset[start:start + 10].astype(np.float64)
            flagged = (block < 0) | (block >= 2**31)
            bad |= flagged.any(axis=0)
            total += np.where(flagged, 0.0, block).sum(axis=0)
    return total, bad


def fit_ring(q: np.ndarray, image: np.ndarray, q0: float, half_width: float, n_bins: int = 80) -> dict | None:
    sel = np.abs(q - q0) < half_width
    if sel.sum() < 200:
        return None
    edges = np.linspace(q0 - half_width, q0 + half_width, n_bins + 1)
    counts, _ = np.histogram(q[sel], edges)
    sums, _ = np.histogram(q[sel], edges, weights=image[sel])
    ok = counts > 20
    if ok.sum() < 20:
        return None
    x = 0.5 * (edges[1:] + edges[:-1])[ok]
    y = sums[ok] / counts[ok]
    guess = [y.max() - np.median(y), x[np.argmax(y)], half_width / 8, float(np.median(y)), 0.0]
    try:
        p, cov = curve_fit(peak, x, y, p0=guess, maxfev=20000)
    except RuntimeError:
        return None
    if not (p[0] > 0 and abs(p[1] - q0) < half_width and 0 < abs(p[2]) < half_width):
        return None
    return {"q_fit": float(p[1]), "q_sigma": float(np.sqrt(cov[1, 1])), "width": float(abs(p[2])),
            "pixels": int(sel.sum()), "x": x, "y": y, "p": p}


def main() -> None:
    ch.argument_parser(__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    prep = ch.prepare(HERE / "work", labels=[])
    results = {}
    fig, axes = plt.subplots(len(CALIBRANTS), 4, figsize=(12, 2.4 * len(CALIBRANTS)))
    for row, (name, (subdir, scan, det, position, reflections)) in enumerate(CALIBRANTS.items()):
        frame = prep.frames[f"{det}_{position}"]
        image, bad = summed_image(subdir, scan, det)
        with h5py.File(prep.masks[det], "r") as f:
            mask = f["entry/mask/mask"][()].astype(bool) | bad
        geo = ch.independent_geometry(frame, ch.SHAPES[det])
        q = geo["q"][~mask]
        img = image[~mask]
        rows = {}
        for col, (label, q0) in enumerate(reflections.items()):
            fit = fit_ring(q, img, q0, half_width=0.04 * q0)
            ax = axes[row, col]
            if fit is None:
                rows[label] = {"q_expected": q0, "fitted": False}
                ax.set_axis_off()
                continue
            lam_nm = frame["wavelength"] * 1e9
            tth_meas = 2 * np.arcsin(fit["q_fit"] * lam_nm / (4 * np.pi))
            tth_true = 2 * np.arcsin(q0 * lam_nm / (4 * np.pi))
            implied = frame["det_z"] * np.tan(tth_meas) / np.tan(tth_true)
            rows[label] = {"q_expected": q0, "q_fit": fit["q_fit"], "q_sigma": fit["q_sigma"],
                           "relative_residual": fit["q_fit"] / q0 - 1, "fwhm_rel": 2.355 * fit["width"] / q0,
                           "implied_distance_m": float(implied), "pixels": fit["pixels"], "fitted": True}
            ax.plot(fit["x"], fit["y"], ".", ms=2, color="#257de0")
            xx = np.linspace(fit["x"].min(), fit["x"].max(), 300)
            ax.plot(xx, peak(xx, *fit["p"]), "-", lw=0.8, color="#f47230")
            ax.axvline(q0, color="#666666", lw=0.8, ls="--")
            ax.set_title(f"{name.split(' (')[0]} {label}: {1e2 * (fit['q_fit'] / q0 - 1):+.2f} %", fontsize=8)
            ax.tick_params(labelsize=7)
        for col in range(len(reflections), axes.shape[1]):
            axes[row, col].set_axis_off()
        fitted = [r for r in rows.values() if r["fitted"]]
        results[name] = {
            "scan": scan, "detector": det, "position": position, "provisional_distance_m": frame["det_z"],
            "reflections": rows,
            "mean_relative_residual": float(np.mean([r["relative_residual"] for r in fitted])) if fitted else None,
            "mean_implied_distance_m": float(np.mean([r["implied_distance_m"] for r in fitted])) if fitted else None,
        }
    fig.tight_layout()
    fig.savefig(OUT / "ring_check.png", dpi=140)
    plt.close(fig)
    (OUT / "ring_check.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, r in results.items():
        res, dist = r["mean_relative_residual"], r["mean_implied_distance_m"]
        res_text = "n/a" if res is None else f"{1e2 * res:+.3f} %"
        dist_text = "n/a" if dist is None else f"{dist:.4f} m"
        print(f"{name:32s} L = {r['provisional_distance_m']:.5f} m; mean q residual {res_text}; implied L {dist_text}")
        for label, row in r["reflections"].items():
            if row["fitted"]:
                print(f"    {label}: q {row['q_fit']:.4f} vs {row['q_expected']:.4f} 1/nm "
                      f"({1e2 * row['relative_residual']:+.3f} %), L' = {row['implied_distance_m']:.4f} m")
            else:
                print(f"    {label}: not fitted (outside the unmasked coverage or no peak)")


if __name__ == "__main__":
    main()
