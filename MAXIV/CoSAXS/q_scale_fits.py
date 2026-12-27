"""Both glassy-carbon fits after the q-scale correction (outstanding issues: q scale, SRM 3600 background).

Each detector at each sample position takes the distance its own calibrant gives (ring_check.py), with the silver
behenate d-spacings measured on WAXS (agbeh_waxs_check.py): day one 5.949 nm, day two 5.846 nm. The SRM 3600 gets
the day-two (P3) empty beam as its background, as the maintainer decided on 22 Dec (the P1 frame over-subtracts).
For contrast, ``q_rings_nominal_d`` uses the nominal d001 = 5.838 nm for both silver behenates, and
``first_prototype`` repeats the first prototype (the ``.poni`` distances, +13 mm at the Risse position, the P1
background for the SRM 3600).

Since 22 Dec the ``q_rings`` settings are the prototype's defaults (``cosaxs_helpers.RING_DISTANCE_M``); this script
checks that those constants still equal the distances computed here. All runs use the comparison pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cosaxs_helpers as ch
from diagnostics import references
from run_prototype import HERE, run

PONI = ch.PONI_DISTANCE_M
AGBH_NOMINAL = 5.838
OUT = HERE / "work" / "q_scale_fits"


def ring_distances(specimen_d: bool) -> dict[tuple[str, str], float]:
    rings = json.loads((HERE / "work" / "ring_check" / "ring_check.json").read_text())
    waxs = json.loads((HERE / "work" / "agbeh_waxs_check" / "agbeh_waxs_check.json").read_text())
    d1 = waxs["AgBh 133766 (day one, coin)"]["d001_nm_mean"] if specimen_d else AGBH_NOMINAL
    d2 = waxs["AgBeh 138044 (day two, Risse)"]["d001_nm_mean"] if specimen_d else AGBH_NOMINAL
    return {
        ("saxs", "coin"): rings["AgBh 133766 (day one, coin)"]["mean_implied_distance_m"] * d1 / AGBH_NOMINAL,
        ("saxs", "risse"): rings["AgBeh 138044 (day two, Risse)"]["mean_implied_distance_m"] * d2 / AGBH_NOMINAL,
        ("waxs", "coin"): rings["LaB6 133760 (day one, coin)"]["mean_implied_distance_m"],
        ("waxs", "risse"): rings["CeO2 138039 (day two, Risse)"]["mean_implied_distance_m"],
    }


def variant(name: str, specimen_d: bool) -> tuple[ch.Variant, dict]:
    dist = ring_distances(specimen_d)
    return ch.Variant(
        name,
        coin_offsets_m=tuple((det, round(dist[(det, "coin")] - PONI[det], 5)) for det in ("saxs", "waxs")),
        risse_offsets_m=tuple((det, round(dist[(det, "risse")] - PONI[det], 5)) for det in ("saxs", "waxs")),
    ), {f"{det}_{pos}": round(v, 5) for (det, pos), v in dist.items()}


def check_defaults() -> None:
    """The prototype's default distances must be the ones the ring and silver behenate fits give."""
    dist = ring_distances(True)
    worst = max(abs(dist[k] - ch.RING_DISTANCE_M[k]) for k in dist)
    assert worst < 1e-5, f"cosaxs_helpers.RING_DISTANCE_M is out of date by {worst * 1e3:.3f} mm: {dist}"


def curves(out_dir: Path) -> dict:
    cal = np.load(out_dir / "summary.npy", allow_pickle=True).item()["calibration"]
    sf = cal["srm"][0]
    return {"srm": (cal["srm_curve"]["q_1_per_nm"], cal["srm_curve"]["I"] * sf),
            "gcl": (cal["gcl_on_srm_scale"]["q_1_per_nm"], cal["gcl_on_srm_scale"]["I"]),
            "srm_scale": float(sf), "gcl_scale": float(cal["gcl"][0])}


def ratios(q, intensity, ref, lo, hi) -> dict:
    ok = np.isfinite(intensity) & (q >= ref[0].min()) & (q <= ref[0].max())
    r = np.full_like(q, np.nan)
    r[ok] = intensity[ok] / np.interp(q[ok], *ref)
    sel = ok & (q >= lo) & (q <= hi)
    own = np.sum(r[sel]) / np.sum(r[sel] ** 2)  # scale-only, relative least squares
    return {"ratio": r, "own_scale_factor": float(own), "rms_own_scale": float(np.sqrt(np.mean((own * r[sel] - 1) ** 2))),
            "bands_on_srm_scale": {f"{a}-{b}": float(np.nanmedian(r[ok & (q >= a) & (q < b)]))
                                   for a, b in ((0.06, 0.12), (0.12, 0.2), (0.2, 0.4), (0.4, 1.0), (1.0, 2.0), (2.0, 3.0))}}


def main() -> None:
    ch.argument_parser(__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    refs = references()
    table = {}
    check_defaults()
    from diagnostics import PONI_GEOMETRY

    run(ch.Variant("first_prototype", srm_background="empty_beam_p1", **PONI_GEOMETRY), frames=1, render=False,
        comparison=True)
    runs = {"first_prototype (.poni geometry, P1 background)": (HERE / "work" / "output_first_prototype", None)}
    for name, specimen_d in (("q_rings", True), ("q_rings_nominal_d", False)):
        v, dist = variant(name, specimen_d)
        run(v, frames=1, render=False, comparison=True)
        runs[name] = (HERE / "work" / f"output_{name}", dist)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
    styles = {"first_prototype (.poni geometry, P1 background)": dict(color="0.6", lw=0.8, ls=":"),
              "q_rings": dict(color="C3", lw=1.2), "q_rings_nominal_d": dict(color="C0", lw=0.8, ls="--")}
    for name, (out_dir, dist) in runs.items():
        c = curves(out_dir)
        row = {"distances_m": dist, "srm_scale": c["srm_scale"], "gcl_scale": c["gcl_scale"],
               "gcl_over_srm_modacor": c["gcl_scale"] / c["srm_scale"]}
        for col, (std, (lo, hi)) in enumerate((("srm", (0.2, 2.0)), ("gcl", (0.12, 2.0)))):
            q, intensity = c[std]
            res = ratios(q, intensity, refs[std], lo, hi)
            row[std] = {k: v for k, v in res.items() if k != "ratio"}
            ok = np.isfinite(res["ratio"])
            axes[0, col].loglog(q[ok], intensity[ok], **styles[name], label=name)
            axes[1, col].semilogx(q[ok], res["ratio"][ok], **styles[name])
            if name == "q_rings":
                axes[0, col].loglog(*refs[std], "k-", lw=0.8, label="reference")
            axes[1, col].axvspan(lo, hi, color="0.93", zorder=0)
        row["gcl_over_srm_own_scale"] = row["gcl"]["own_scale_factor"] / row["srm"]["own_scale_factor"]
        table[name] = row
    for col, title in enumerate(("SRM 3600 (day one, coin-cell position)", "GC L (day two, Risse position)")):
        axes[0, col].set_title(title)
        axes[0, col].set_ylabel("I on the SRM 3600 scale (1/(m sr))")
        axes[1, col].set_ylabel("measured / reference")
        axes[1, col].set_xlabel("q (1/nm)")
        axes[1, col].axhline(1, color="k", lw=0.5)
        axes[1, col].set_ylim(0.85, 1.15)
        axes[0, col].legend(fontsize=7)
    fig.suptitle("Both glassy-carbon fits on the SRM 3600 scale (grey band: fit range)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "q_scale_fits.png", dpi=130)
    (OUT / "q_scale_fits.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    for name, row in table.items():
        print(f"{name}: GC L / SRM = {row['gcl_over_srm_modacor']:.4f} (MoDaCor), "
              f"{row['gcl_over_srm_own_scale']:.4f} (own-scale relative LSQ); distances {row['distances_m']}")
        for std in ("srm", "gcl"):
            b = row[std]["bands_on_srm_scale"]
            print(f"   {std}: rms (own scale) {100 * row[std]['rms_own_scale']:.2f} %; bands "
                  + " ".join(f"{k}:{v:.3f}" for k, v in b.items()))


if __name__ == "__main__":
    main()
