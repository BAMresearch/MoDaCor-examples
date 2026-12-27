"""Diagnostic variants for the disagreement between the SRM 3600 and GC L scales (M2 prototype, plan §4, §5).

Each variant changes one thing against the baseline (ring-calibrated distances, the P3 empty beam as the SRM 3600
background; 22 Dec) and runs frame 0 of the comparison pipeline, which fits both glassy carbons. Its inputs are
separate files (named by fingerprint), its results go to ``work/output_<variant>/`` (the baseline's to
``work/output_comparison/``), and the comparison to ``work/diagnostics/``:

- ``poni_geometry``: the first prototype's geometry, the day-one ``.poni`` at the coin-cell position and +13 mm at
  the Risse position, for both detectors;
- ``no_c``: no scattered-photon factor (T_a = T_d) for standards and cell content;
- ``srm_background_p1``: the day-one (P1) empty beam as the SRM 3600 background, as in the first prototype (one
  0.1 s frame taken before the slit alignment; it over-subtracts at low q);
- ``srm_no_background``: no background for the SRM 3600 (the P1 frame scaled by zero);
- ``coin_distance_plus1``, ``coin_distance_minus1``: the coin-cell SAXS distance ±1 %, which stretches the SRM 3600's
  q scale (and its solid angle) independently of the Risse geometry.

The earlier variants ``ring_distances`` and ``risse_shift_from_ceo2`` tested ring distances against the ``.poni``
geometry; ``q_scale_fits.py`` settled that question and the baseline now uses ring distances.

An offline check (``flat_background_fit``, numpy, not a MoDaCor step: the lognormal fit in FindScaleFactor1D has no
background term) fits each standard's baseline curve as reference = a I + b over its fit range, with equal relative
weights, to test whether a flat additive term explains the shape mismatch.

None of these is a correction. They show which candidate moves the ratio, and the SRM 3600's shape, by how much.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cosaxs_helpers as ch
from run_prototype import GC_L_REFERENCE, HERE, SRM_REFERENCE, run

BASE = ch.Variant()
COIN_SAXS_1PCT = 0.01 * ch.RING_DISTANCE_M[("saxs", "coin")]
BASE_COIN_SAXS = dict(BASE.coin_offsets_m)["saxs"]
PONI_GEOMETRY = {"risse_offsets_m": (("saxs", 0.013), ("waxs", 0.013)), "coin_offsets_m": (("saxs", 0.0), ("waxs", 0.0))}

VARIANTS = [
    BASE,
    ch.Variant("poni_geometry", **PONI_GEOMETRY),
    ch.Variant("no_c", scattered_photon_factor=False),
    ch.Variant("srm_background_p1", srm_background="empty_beam_p1"),
    ch.Variant("srm_no_background", srm_background="empty_beam_p1", background_scale=(("empty_beam_p1", 0.0),)),
    ch.Variant("coin_distance_plus1", coin_offsets_m=(("saxs", BASE_COIN_SAXS + COIN_SAXS_1PCT), BASE.coin_offsets_m[1])),
    ch.Variant("coin_distance_minus1", coin_offsets_m=(("saxs", BASE_COIN_SAXS - COIN_SAXS_1PCT), BASE.coin_offsets_m[1])),
]
OUT = HERE / "work" / "diagnostics"


def references() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    gc = np.genfromtxt(GC_L_REFERENCE, skip_header=42, delimiter="\t")
    srm = np.genfromtxt(SRM_REFERENCE, delimiter="\t")
    return {"gcl": (gc[:, 0] * 10, gc[:, 1] * 100), "srm": (srm[:, 0] * 10, srm[:, 1])}  # 1/nm, 1/(m sr)


def band(q: np.ndarray, ratio: np.ndarray, lo: float, hi: float) -> float:
    sel = (q >= lo) & (q <= hi) & np.isfinite(ratio)
    return float(np.mean(ratio[sel]))


def metrics(summary: dict, refs: dict) -> dict[str, float]:
    cal = summary["_calibration"]
    srm_sf = cal["srm"][0]
    srm, gcl = cal["srm_curve"], cal["gcl_on_srm_scale"]
    rs = srm["I"] * srm_sf / np.interp(srm["q_1_per_nm"], *refs["srm"])
    rg = gcl["I"] / np.interp(gcl["q_1_per_nm"], *refs["gcl"])
    return {
        "srm_scale": srm_sf, "gcl_scale": cal["gcl"][0], "gcl_over_srm": summary["gcl_over_srm_scale"],
        "srm_ratio_0.2-0.4": band(srm["q_1_per_nm"], rs, 0.2, 0.4),
        "srm_ratio_1.5-2.0": band(srm["q_1_per_nm"], rs, 1.5, 2.0),
        "srm_ratio_0.06-0.15": band(srm["q_1_per_nm"], rs, 0.06, 0.15),
        "gcl_ratio_0.12-0.4": band(gcl["q_1_per_nm"], rg, 0.12, 0.4),
        "gcl_ratio_1.0-2.0": band(gcl["q_1_per_nm"], rg, 1.0, 2.0),
    }


def flat_background_fit(output: Path = HERE / "work" / "output_comparison") -> dict[str, dict[str, float]]:
    """Offline: reference = a I + b (and a I alone), relative least squares, on the baseline's standards."""
    refs = references()
    cal = np.load(output / "summary.npy", allow_pickle=True).item()["calibration"]
    sf = cal["srm"][0]
    curves = {"srm": (cal["srm_curve"]["q_1_per_nm"], cal["srm_curve"]["I"], (0.2, 2.0)),
              "gcl": (cal["gcl_on_srm_scale"]["q_1_per_nm"], cal["gcl_on_srm_scale"]["I"] / sf, (0.12, 2.0))}
    out: dict[str, dict[str, float]] = {}
    for name, (q, intensity, (lo, hi)) in curves.items():
        sel = (q >= lo) & (q <= hi) & np.isfinite(intensity)
        ref = np.interp(q[sel], *refs[name])
        x, top = intensity[sel] * sf, ref.max()  # columns of similar size keep the problem well conditioned
        design = np.c_[x / ref, top / ref]
        (a, b), *_ = np.linalg.lstsq(design, np.ones(sel.sum()), rcond=None)
        (a0,), *_ = np.linalg.lstsq(design[:, :1], np.ones(sel.sum()), rcond=None)
        b *= top
        out[name] = {"scale_only": a0 * sf, "scale_with_flat": a * sf, "flat_1_per_m_sr": b,
                     "flat_relative_at_fit_max": b / ref[-1],
                     "rms_scale_only": float(np.std(a0 * x / ref - 1)), "rms_with_flat": float(np.std((a * x + b) / ref - 1))}
    out["gcl_over_srm"] = {"scale_only": out["gcl"]["scale_only"] / out["srm"]["scale_only"],
                           "scale_with_flat": out["gcl"]["scale_with_flat"] / out["srm"]["scale_with_flat"]}
    return out


def main() -> None:
    ch.argument_parser(__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    refs = references()
    table, curves = {}, {}
    for variant in VARIANTS:
        summary = run(variant, frames=1, render=False, comparison=True)
        table[variant.name] = metrics(summary, refs) | {"variant": {k: v for k, v in vars(variant).items()}}
        cal = summary["_calibration"]
        curves[variant.name] = (cal["srm_curve"], cal["srm"][0], cal["gcl_on_srm_scale"])
    table["offline_flat_background_fit"] = flat_background_fit()
    (OUT / "diagnostics.json").write_text(json.dumps(table, indent=2, default=str), encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    colours = plt.cm.tab10(np.arange(len(curves)))
    for (name, (srm, sf, gcl)), c in zip(curves.items(), colours):
        q = srm["q_1_per_nm"]
        ax[0].semilogx(q, srm["I"] * sf / np.interp(q, *refs["srm"]), "-", lw=1, color=c, label=name)
        q = gcl["q_1_per_nm"]
        ax[1].semilogx(q, gcl["I"] / np.interp(q, *refs["gcl"]), "-", lw=1, color=c, label=name)
    for a, title in zip(ax, ("SRM 3600 / certified (own fit)", "GC L on the SRM 3600 scale / APS reference")):
        a.axhline(1, color="#666666", lw=0.8)
        a.set_xlim(0.05, 4)
        a.set_ylim(0.8, 1.2)
        a.set_xlabel("q (1/nm)")
        a.set_title(title, loc="left", fontsize=9)
    ax[0].set_ylabel("measured / reference")
    ax[1].legend(fontsize=7, loc="lower left")
    fig.savefig(OUT / "diagnostics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    keys = ["gcl_over_srm", "srm_ratio_0.06-0.15", "srm_ratio_0.2-0.4", "srm_ratio_1.5-2.0", "gcl_ratio_0.12-0.4",
            "gcl_ratio_1.0-2.0"]
    print(f"{'variant':22s}" + "".join(f"{k:>20s}" for k in keys))
    for name, row in table.items():
        if name.startswith("offline"):
            continue
        print(f"{name:22s}" + "".join(f"{row[k]:20.4f}" for k in keys))


if __name__ == "__main__":
    main()
