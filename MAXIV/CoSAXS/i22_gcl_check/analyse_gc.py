"""Residuals of the I22 GC L curve against its reference, and a fit with a flat term."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from modacor import ureg  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cosaxs_helpers as ch  # noqa: E402

HERE = Path(__file__).resolve().parent.parent / "work" / "i22_gcl_check"
BANDS = [(0.12, 0.2), (0.2, 0.4), (0.4, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0)]


def load(tag: str):
    z = np.load(HERE / f"gc_{tag}.npz")
    meta = json.loads((HERE / f"gc_{tag}.json").read_text())
    # Put the measured curve in the reference's units; the fitted factor is dimensionless.
    to_ref = (1 * ureg.Unit(meta["gc_units"])).to(meta["ref_units"]).magnitude
    return z, meta, to_ref


def analyse(tag: str, fit_range=(0.12, 2.0)) -> dict:
    z, meta, to_ref = load(tag)
    q, i_raw = z["gc_q_nm"], z["gc_I"] * to_ref
    rq, ri = z["ref_q_nm"], z["ref_I"]
    order = np.argsort(rq)
    rq, ri = rq[order], ri[order]
    ok = np.isfinite(i_raw) & (i_raw > 0) & (q >= rq.min()) & (q <= rq.max())
    ref_on_q = np.full_like(q, np.nan)
    ref_on_q[ok] = np.interp(q[ok], rq, ri)
    scale = meta["scale"]
    # Check which unit convention the MoDaCor factor follows.
    band = ok & (q >= fit_range[0]) & (q <= fit_range[1])
    naive = float(np.median(ref_on_q[band] / (z["gc_I"][band])))
    converted = float(np.median(ref_on_q[band] / i_raw[band]))
    i_scaled = i_raw * scale if abs(np.log(converted / scale)) < abs(np.log(naive / scale)) else z["gc_I"] * scale
    ratio = i_scaled / ref_on_q
    bands = {f"{lo}-{hi}": float(np.nanmedian(ratio[ok & (q >= lo) & (q < hi)]))
             if np.any(ok & (q >= lo) & (q < hi)) else None for lo, hi in BANDS}
    rms_scale = float(np.sqrt(np.nanmean((ratio[band] - 1) ** 2)))

    # Offline least squares in relative terms: ref = a*I + b, weighted by 1/ref (relative residuals).
    a_col, b_col = i_raw[band] / ref_on_q[band], 1.0 / ref_on_q[band]
    A = np.column_stack([a_col / np.linalg.norm(a_col), b_col / np.linalg.norm(b_col)])
    coef, *_ = np.linalg.lstsq(A, np.ones(band.sum()), rcond=None)
    a = coef[0] / np.linalg.norm(a_col)
    b = coef[1] / np.linalg.norm(b_col)
    resid_flat = (a * i_raw[band] + b) / ref_on_q[band] - 1
    a_only = float(np.sum(a_col) / np.sum(a_col**2))
    ratio_flat = (a * i_raw + b) / ref_on_q
    return {
        "tag": tag, "scale_modacor": scale, "scale_median_check": converted, "scale_naive_units": naive,
        "q_range_nm": [float(q[ok].min()), float(q[ok].max())],
        "ref_q_range_nm": [float(rq.min()), float(rq.max())],
        "band_ratio_scaled_over_ref": bands, "rms_rel_scale_only": rms_scale,
        "flat_fit": {"a": float(a), "b_per_cm_sr": float(b), "a_over_scale_only": float(a / a_only),
                     "rms_rel": float(np.sqrt(np.mean(resid_flat**2))),
                     "b_over_ref_at": {f"{x}": float(b / np.interp(x, rq, ri)) for x in (0.2, 0.5, 1.0, 2.0)}},
        "_plot": (q, ok, ratio, ratio_flat, i_scaled, ref_on_q, rq, ri),
    }


def plot(results: list[dict], out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for r in results:
        q, ok, ratio, ratio_flat, i_scaled, ref_on_q, rq, ri = r["_plot"]
        ax1.loglog(q[ok], i_scaled[ok], ".", ms=3, label=f"I22 GC L, {r['tag']} (scale only)")
        ax2.semilogx(q[ok], ratio[ok], "-", lw=1, label=f"{r['tag']}: scale only")
        ax2.semilogx(q[ok], ratio_flat[ok], "--", lw=1, label=f"{r['tag']}: scale + flat")
    ax1.loglog(rq, ri, "k-", lw=1, label="GC L reference (APS)")
    ax1.set_xlabel("q (1/nm)"), ax1.set_ylabel("I (1/(cm sr))"), ax1.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.axvspan(0.12, 2.0, color="0.9", zorder=0)
    ax2.axhline(1, color="k", lw=0.5)
    ax2.set_ylim(0.8, 1.3)
    ax2.set_xlabel("q (1/nm)"), ax2.set_ylabel("measured / reference"), ax2.legend(fontsize=8)
    ax2.set_title("grey: fit range 0.12-2.0 1/nm")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    parser = ch.argument_parser(__doc__)
    parser.add_argument("tags", nargs="*", default=["baseline"],
                        help="the runs of run_gc.py to analyse, by tag (reads work/i22_gcl_check/gc_<tag>.npz and .json)")
    tags = parser.parse_args().tags
    res = [analyse(t) for t in tags]
    for r in res:
        print(json.dumps({k: v for k, v in r.items() if k != "_plot"}, indent=1))
    plot(res, HERE / "i22_gc_check.png")
    (HERE / "i22_gc_check.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "_plot"} for r in res],
                                                       indent=1))
