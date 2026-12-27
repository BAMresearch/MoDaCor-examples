"""Are the calibrants' rings where they should be, on the adopted (ring-calibrated) geometry?

``ring_check.py`` fitted the four strongest reflections of each calibrant to give each detector at each sample
position its distance (``cosaxs_helpers.RING_DISTANCE_M``). This script checks the result with every reflection
inside the detector's unmasked coverage. For each calibrant the frames are summed, q is computed per pixel from
the default frame (ring-calibrated distance, beam centre from the beamline ``.poni``, no tilt) by independent
untilted formulas (``cosaxs_helpers.independent_geometry``), and each reflection is fitted in a narrow q window with
a Gaussian on a linear background.

Each calibrant sets its own distance, so its mean residual is near zero by construction. What the check can show is
everything else: whether all reflections of one calibrant agree (a trend with q points at the wavelength, a tilt or
the lattice value), and whether each ring is round and centred. For that, the ring radius is also fitted in four
azimuthal sectors (right, up, left, down on the detector image): opposite sectors give the beam-centre offset along
that axis, and the mean radii of the two axes the ellipticity a tilt would cause.

The lattice value itself cancels against the distance, except through the curvature of a flat detector:
r = L tan(2 arcsin(k s)), with s = λ/(2d) of each reflection. Fitting L and k together over rings at different 2θ
gives k - 1, the relative excess of λ/a (or λ/d) over its nominal value, independent of the distance. This needs a
wide 2θ range: it works for LaB6 (9.5-19°), barely for CeO2 (two rings), and not for the silver behenates (< 3°).

Temporary: these ring scripts go once MoDaCor fits rings itself.

Lattice values as in ring_check.py (silver behenate d001 = 5.8380 nm, Huang et al. 1993,
https://doi.org/10.1107/S0021889892009762; LaB6 a = 0.4156826 nm, NIST SRM 660c; CeO2 a = 0.5411651 nm, NIST
SRM 674b). None of the specimens measured is a certified SRM, so these values are nominal. For the silver
behenates the expected q comes from each specimen's own d001 measured on WAXS (agbeh_waxs_check.py), as for the
distances; the residual against the nominal d001 is given alongside.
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
from ring_check import AGBH_D, CEO2_A, LAB6_A, fit_ring, peak, summed_image

HERE = Path(__file__).resolve().parent
OUT = HERE / "work" / "ring_residuals"
AGBEH_WAXS = HERE / "work" / "agbeh_waxs_check" / "agbeh_waxs_check.json"
SECTORS = {"right": 0.0, "up": 90.0, "left": 180.0, "down": 270.0}  # centre of each 90° sector, degrees
COLOURS = {"AgBh 133766 (day one, coin)": "#257de0", "AgBeh 138044 (day two, Risse)": "#7a3fbf",
           "LaB6 133760 (day one, coin)": "#f47230", "CeO2 138039 (day two, Risse)": "#2a9d5b"}


def cubic_reflections(a_nm: float, rule: str, s_max: int = 40) -> dict[str, float]:
    """Expected q (1/nm) of cubic reflections up to h² + k² + l² = s_max: 'P' (all hkl) or 'F' (hkl unmixed)."""
    out: dict[str, float] = {}
    for s in range(1, s_max + 1):
        hkl = next(((h, k, l) for h in range(int(np.sqrt(s)), -1, -1) for k in range(h, -1, -1)
                    for l in range(k, -1, -1) if h * h + k * k + l * l == s
                    and (rule == "P" or len({h % 2, k % 2, l % 2}) == 1)), None)
        if hkl:
            out["".join(map(str, hkl))] = 2 * np.pi * np.sqrt(s) / a_nm
    return out


def agbeh_orders(d_nm: float, orders: range = range(1, 11)) -> dict[str, float]:
    return {f"{n:03d}": 2 * np.pi * n / d_nm for n in orders}


def specimen_d001() -> dict[str, float]:
    """Each silver behenate's d001 measured on WAXS, or the nominal value when agbeh_waxs_check has not run."""
    if not AGBEH_WAXS.exists():
        print(f"note: {AGBEH_WAXS.name} not found; the silver behenates use the nominal d001 = {AGBH_D} nm")
        return {"day_one": AGBH_D, "day_two": AGBH_D}
    waxs = json.loads(AGBEH_WAXS.read_text())
    return {"day_one": waxs["AgBh 133766 (day one, coin)"]["d001_nm_mean"],
            "day_two": waxs["AgBeh 138044 (day two, Risse)"]["d001_nm_mean"]}


def calibrants() -> dict[str, tuple]:
    d = specimen_d001()
    return {
        # name: (subdir, scan, detector, position, {label: expected q in 1/nm}, d001 used or None)
        "AgBh 133766 (day one, coin)": ("day_one", 133766, "saxs", "coin", agbeh_orders(d["day_one"]), d["day_one"]),
        "LaB6 133760 (day one, coin)": ("day_one", 133760, "waxs", "coin", cubic_reflections(LAB6_A, "P"), None),
        "CeO2 138039 (day two, Risse)": ("", 138039, "waxs", "risse", cubic_reflections(CEO2_A, "F"), None),
        "AgBeh 138044 (day two, Risse)": ("", 138044, "saxs", "risse", agbeh_orders(d["day_two"]), d["day_two"]),
    }


def window(q0: float, all_q: list[float], fraction: float) -> float:
    """Half-width of the fit window: a fraction of q0, but less than half-way to the nearest other reflection."""
    others = [abs(q - q0) for q in all_q if q != q0]
    return min(fraction * q0, 0.45 * min(others)) if others else fraction * q0


def significant(fit: dict | None) -> dict | None:
    """Keep a fit only if the peak stands well out of the scatter of the data around it."""
    if fit is None:
        return None
    scatter = np.std(fit["y"] - peak(fit["x"], *fit["p"]))
    return fit if fit["p"][0] > 5 * scatter else None


def check(name: str, spec: tuple, prep: ch.Prepared) -> tuple[dict, list]:
    subdir, scan, det, position, reflections, d001 = spec
    frame = prep.frames[f"{det}_{position}"]
    image, bad = summed_image(subdir, scan, det)
    with h5py.File(prep.masks[det], "r") as f:
        mask = f["entry/mask/mask"][()].astype(bool) | bad
    geo = ch.independent_geometry(frame, ch.SHAPES[det])
    rows_i, cols_i = np.indices(ch.SHAPES[det], dtype=np.float64)
    x = (cols_i + 0.5) * frame["pixel_fast"] - frame["det_x"]
    y = (rows_i + 0.5) * frame["pixel_slow"] - frame["det_y"]
    radius = np.hypot(x, y)[~mask]
    phi = np.degrees(np.arctan2(-y, x))[~mask] % 360  # 0° right (increasing column), 90° up (decreasing row)
    q, img = geo["q"][~mask], image[~mask]
    lam_nm = frame["wavelength"] * 1e9
    fraction = 0.04 if det == "saxs" else 0.015
    all_q = list(reflections.values())
    rows, profiles = {}, []
    for label, q0 in reflections.items():
        half = window(q0, all_q, fraction)
        fit = significant(fit_ring(q, img, q0, half_width=half))
        if fit is None:
            continue
        tth_meas = 2 * np.arcsin(fit["q_fit"] * lam_nm / (4 * np.pi))
        tth_true = 2 * np.arcsin(q0 * lam_nm / (4 * np.pi))
        row = {"q_expected": q0, "q_fit": fit["q_fit"], "q_sigma": fit["q_sigma"],
               "relative_residual": fit["q_fit"] / q0 - 1, "fwhm_rel": 2.355 * fit["width"] / q0,
               "implied_distance_m": float(frame["det_z"] * np.tan(tth_meas) / np.tan(tth_true)),
               "pixels": fit["pixels"]}
        if d001 is not None:
            row["relative_residual_nominal_d001"] = fit["q_fit"] / (q0 * d001 / AGBH_D) - 1
        r0 = frame["det_z"] * np.tan(tth_true)
        sectors = {}
        for sector, centre in SECTORS.items():
            inside = np.abs((phi - centre + 180) % 360 - 180) < 45
            sfit = significant(fit_ring(radius[inside], img[inside], r0, half_width=half * r0 / q0, n_bins=60))
            if sfit is not None:
                sectors[sector] = {"radius_m": sfit["q_fit"], "radius_sigma_m": sfit["q_sigma"],
                                   "relative_radius_residual": sfit["q_fit"] / r0 - 1}
        row["sectors"] = sectors
        pitch = frame["pixel_fast"]
        if "right" in sectors and "left" in sectors:
            row["centre_offset_right_px"] = (sectors["right"]["radius_m"] - sectors["left"]["radius_m"]) / 2 / pitch
        if "up" in sectors and "down" in sectors:
            row["centre_offset_up_px"] = (sectors["up"]["radius_m"] - sectors["down"]["radius_m"]) / 2 / pitch
        if all(s in sectors for s in SECTORS):
            horizontal = (sectors["right"]["radius_m"] + sectors["left"]["radius_m"]) / 2
            vertical = (sectors["up"]["radius_m"] + sectors["down"]["radius_m"]) / 2
            row["ellipticity"] = horizontal / vertical - 1
        rows[label] = row
        profiles.append((label, q0, fit))
    resid = np.array([r["relative_residual"] for r in rows.values()])
    qs = np.array([r["q_expected"] for r in rows.values()])
    result = {
        "scan": scan, "detector": det, "position": position, "distance_m": frame["det_z"],
        "d001_nm_used": d001, "n_fitted": len(rows), "reflections": rows,
        "fitted_q_range": [float(qs.min()), float(qs.max())] if len(rows) else None,
        "mean_relative_residual": float(resid.mean()) if len(rows) else None,
        "rms_relative_residual": float(resid.std()) if len(rows) else None,
        "residual_slope_per_inv_nm": float(np.polyfit(qs, resid, 1)[0]) if len(rows) > 2 else None,
    }
    return result, profiles


def lattice_scale(result: dict, wavelength_nm: float) -> dict | None:
    """Fit r = L tan(2 arcsin(k s)) to the ring radii: k - 1 is the excess of λ/a over nominal, free of L."""
    refl = result["reflections"].values()
    if len(refl) < 2:
        return None
    qe = np.array([r["q_expected"] for r in refl])
    qm = np.array([r["q_fit"] for r in refl])
    sq = np.array([r["q_sigma"] for r in refl])
    s = qe * wavelength_nm / (4 * np.pi)
    length = result["distance_m"]
    radius = length * np.tan(2 * np.arcsin(qm * wavelength_nm / (4 * np.pi)))
    sigma = length * np.tan(2 * np.arcsin((qm + sq) * wavelength_nm / (4 * np.pi))) - radius

    def model(x: np.ndarray, distance: float, k: float) -> np.ndarray:
        return distance * np.tan(2 * np.arcsin(k * x))

    p, cov = curve_fit(model, s, radius, p0=[length, 1.0], sigma=sigma, absolute_sigma=True)
    dof = len(s) - 2
    chi2 = float(np.sum(((radius - model(s, *p)) / sigma) ** 2) / dof) if dof else None
    err = np.sqrt(np.diag(cov)) * max(1.0, np.sqrt(chi2 or 1.0))
    return {"two_theta_deg": [float(np.degrees(2 * np.arcsin(s.min()))), float(np.degrees(2 * np.arcsin(s.max())))],
            "lambda_over_a_excess": float(p[1] - 1), "lambda_over_a_excess_sigma": float(err[1]),
            "distance_m": float(p[0]), "distance_sigma_m": float(err[0]), "reduced_chi2": chi2,
            "note": "sigma scaled by sqrt(reduced chi2) when above 1; with two rings the fit is exact (no chi2)"}


def plot_summary(results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, r in results.items():
        refl = r["reflections"]
        if not refl:
            continue
        q = np.array([v["q_expected"] for v in refl.values()])
        res = 1e2 * np.array([v["relative_residual"] for v in refl.values()])
        err = 1e2 * np.array([v["q_sigma"] / v["q_expected"] for v in refl.values()])
        ax = axes[0] if r["detector"] == "saxs" else axes[1]
        ax.errorbar(q, res, err, fmt="o", ms=4, capsize=2, color=COLOURS[name], label=name)
    for ax, title in zip(axes, ("SAXS (Eiger)", "WAXS (Pilatus)")):
        ax.axhline(0, color="#666666", lw=0.8)
        ax.set_xlabel("expected q (1/nm)")
        ax.set_ylabel("q measured / q expected - 1 (%)")
        ax.set_title(f"{title}, ring-calibrated distances", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "ring_residuals.png", dpi=140)
    plt.close(fig)


def plot_profiles(profiles: dict) -> None:
    n_max = max(len(p) for p in profiles.values())
    fig, axes = plt.subplots(len(profiles), n_max, figsize=(1.9 * n_max, 1.9 * len(profiles)), squeeze=False)
    for row, (name, prof) in enumerate(profiles.items()):
        for col in range(n_max):
            ax = axes[row, col]
            if col >= len(prof):
                ax.set_axis_off()
                continue
            label, q0, fit = prof[col]
            ax.plot(fit["x"], fit["y"], ".", ms=2, color="#257de0")
            xx = np.linspace(fit["x"].min(), fit["x"].max(), 300)
            ax.plot(xx, peak(xx, *fit["p"]), "-", lw=0.8, color="#f47230")
            ax.axvline(q0, color="#666666", lw=0.8, ls="--")
            ax.set_title(f"{name.split(' (')[0]} {label}: {1e2 * (fit['q_fit'] / q0 - 1):+.3f} %", fontsize=7)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "ring_residuals_profiles.png", dpi=110)
    plt.close(fig)


def report(results: dict) -> None:
    for name, r in results.items():
        if not r["n_fitted"]:
            print(f"{name}: no reflection fitted")
            continue
        lo, hi = r["fitted_q_range"]
        lat = r.get("lattice_scale")
        if lat:
            print(f"  {name}: L and λ/a fitted together over 2θ {lat['two_theta_deg'][0]:.1f}-"
                  f"{lat['two_theta_deg'][1]:.1f}°: λ/a {1e2 * lat['lambda_over_a_excess']:+.2f} ± "
                  f"{1e2 * lat['lambda_over_a_excess_sigma']:.2f} % above nominal, L {lat['distance_m']:.4f} m")
        slope = r["residual_slope_per_inv_nm"]
        trend = "n/a" if slope is None else f"{1e2 * slope * (hi - lo):+.3f} % over the range"
        print(f"{name}: L = {r['distance_m']:.5f} m, {r['n_fitted']} reflections, q {lo:.2f}-{hi:.2f} 1/nm; "
              f"mean {1e2 * r['mean_relative_residual']:+.3f} %, rms {1e2 * r['rms_relative_residual']:.3f} %, "
              f"trend {trend}")
        for label, row in r["reflections"].items():
            extra = ""
            if "relative_residual_nominal_d001" in row:
                extra += f"; vs nominal d001 {1e2 * row['relative_residual_nominal_d001']:+.2f} %"
            if "centre_offset_right_px" in row:
                extra += f"; centre right {row['centre_offset_right_px']:+.2f} px"
            if "centre_offset_up_px" in row:
                extra += f"; centre up {row['centre_offset_up_px']:+.2f} px"
            if "ellipticity" in row:
                extra += f"; ellipticity {1e2 * row['ellipticity']:+.3f} %"
            print(f"    {label}: {1e2 * row['relative_residual']:+.3f} ± {1e2 * row['q_sigma'] / row['q_expected']:.3f} %"
                  f" at {row['q_expected']:.3f} 1/nm, sectors {','.join(row['sectors']) or '-'}{extra}")


def main() -> None:
    ch.argument_parser(__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    prep = ch.prepare(HERE / "work", labels=[])
    results, profiles = {}, {}
    for name, spec in calibrants().items():
        results[name], profiles[name] = check(name, spec, prep)
        frame = prep.frames[f"{spec[2]}_{spec[3]}"]
        results[name]["lattice_scale"] = lattice_scale(results[name], frame["wavelength"] * 1e9)
    plot_summary(results)
    plot_profiles(profiles)
    (OUT / "ring_residuals.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    report(results)


if __name__ == "__main__":
    main()
