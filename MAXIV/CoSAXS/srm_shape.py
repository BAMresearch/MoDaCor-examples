"""The SRM 3600 shape problem (outstanding issue 3), shown three ways, on the ring-calibrated run ``q_rings``.

0. The plain log-log I(q): the measured SRM 3600 on its fitted scale, with the certified points.

1. Measured / reference, with the 59 tabulated points marked and two interpolations of the table (linear in q and I,
   as FindScaleFactor1D uses, and linear in log q and log I), so a pure interpolation effect would show.
2. Measured SRM 3600 / measured GC L against reference SRM 3600 / reference GC L. Both carbons are measured on the
   same detector with ring-calibrated q scales, and the GC L reference is confirmed by the I22 cross-check, so a
   tilt that is in the reference ratio but not in the measured one belongs to the SRM 3600 table.
3. The excess in absolute terms, measured minus reference, to see whether it is flat, proportional or neither.

The certificate's own procedure (NIST SRM 3600, 2016) subtracts one flat background so that measured and certified
curves run parallel at high Q; that fit (scale and flat background, relative weights) is drawn in panel 1 as well.

Run ``q_scale_fits.py`` first (it writes ``work/output_q_rings``).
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
from run_prototype import HERE

OUT = HERE / "work" / "srm_shape"


def loglog_interp(x, xp, fp):
    return np.exp(np.interp(np.log(x), np.log(xp), np.log(fp)))


def main(run_dir: Path = HERE / "work" / "output_q_rings") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    refs = references()
    cal = np.load(run_dir / "summary.npy", allow_pickle=True).item()["calibration"]
    sf = cal["srm"][0]
    q_s, i_s = cal["srm_curve"]["q_1_per_nm"], cal["srm_curve"]["I"] * sf
    q_g, i_g = cal["gcl_on_srm_scale"]["q_1_per_nm"], cal["gcl_on_srm_scale"]["I"]
    # The lanes have the same bin edges, but each bin reports the mean q of its pixels and empty bins drop out, so
    # the measured GC L is interpolated (log-log) onto the SRM 3600's points.
    g_ok = np.isfinite(i_g) & (i_g > 0)
    i_g = np.full_like(q_s, np.nan)
    inside = (q_s >= q_g[g_ok].min()) & (q_s <= q_g[g_ok].max())
    i_g[inside] = loglog_interp(q_s[inside], q_g[g_ok], cal["gcl_on_srm_scale"]["I"][g_ok])
    sq, si = refs["srm"]
    gq, gi = refs["gcl"]

    # Panels 1 and 3: the SRM 3600 wherever its table reaches; panel 2: only where GC L was measured as well.
    both = np.isfinite(i_s) & (q_s >= sq.min()) & (q_s <= sq.max())
    q = q_s[both]
    ref_lin, ref_log = np.interp(q, sq, si), loglog_interp(q, sq, si)
    gref = np.where((q >= gq.min()) & (q <= gq.max()), loglog_interp(np.clip(q, gq.min(), gq.max()), gq, gi), np.nan)
    r_lin, r_log = i_s[both] / ref_lin, i_s[both] / ref_log
    measured_ratio = i_s[both] / i_g[both]
    reference_ratio = np.where(np.isfinite(measured_ratio), ref_log / gref, np.nan)
    # Each ratio normalised to its median over 0.12-0.4 1/nm, so only the shapes are compared.
    low = (q >= 0.12) & (q <= 0.4)
    m_norm, r_norm = measured_ratio / np.nanmedian(measured_ratio[low]), reference_ratio / np.nanmedian(reference_ratio[low])

    # The certificate's procedure: measured = s * table + b, b flat, least squares on relative residuals.
    a_mat = np.column_stack([ref_log, np.ones_like(ref_log)]) / ref_log[:, None]
    (s_flat, b_flat), *_ = np.linalg.lstsq(a_mat, i_s[both] / ref_log, rcond=None)
    r_flat = (i_s[both] - b_flat) / (s_flat * ref_log)

    fig, axes = plt.subplots(4, 1, figsize=(8.5, 13), sharex=True, gridspec_kw={"height_ratios": [1.4, 1, 1, 1]})
    ax = axes[0]
    s_ok = np.isfinite(i_s) & (i_s > 0)
    ax.loglog(q_s[s_ok], i_s[s_ok], "-", color="C3", lw=1.2, label="SRM 3600 measured (CoSAXS, q_rings, own fitted scale)")
    ax.loglog(q_s[s_ok], np.clip(i_s[s_ok] - b_flat, 1e-3, None) / s_flat, "-", color="C2", lw=0.8,
              label="measured, flat background subtracted and rescaled (certificate procedure)")
    ax.loglog(sq, si, "ko", ms=3, mfc="none", label="certified values (59 points, Table 1)")
    ax.axvspan(0.2, 2.0, color="0.93", zorder=0)
    ax.set_ylabel("dSigma/dOmega (1/(m sr))")
    ax.set_title("0. SRM 3600: measured and certified (grey: fit range)", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.semilogx(q, r_lin, color="C3", lw=1.2, label="interpolated linearly (as in FindScaleFactor1D)")
    ax.semilogx(q, r_log, color="C0", lw=0.8, ls="--", label="interpolated in log-log")
    ax.semilogx(q, r_flat, color="C2", lw=0.8,
                label=f"after a flat background, as the certificate prescribes (b = {b_flat:.0f} 1/(m sr))")
    ax.plot(sq, np.interp(sq, q, r_lin, left=np.nan, right=np.nan), "k|", ms=10, label="the 59 tabulated points")
    ax.axhline(1, color="k", lw=0.5)
    ax.axvspan(0.2, 2.0, color="0.93", zorder=0)
    ax.set_ylabel("SRM 3600 measured / reference")
    ax.set_title("1. SRM 3600 against its table (q_rings, SRM 3600 scale; grey: fit range)", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[2]
    ax.semilogx(q, m_norm, color="C3", lw=1.2, label="measured SRM 3600 / measured GC L (CoSAXS)")
    ax.semilogx(q, r_norm, color="k", lw=1.0, label="reference SRM 3600 / reference GC L")
    ax.axhline(1, color="k", lw=0.5)
    ax.set_ylabel("ratio / its median over 0.12-0.4 1/nm")
    ax.set_title("2. The two carbons against each other: instrument-free comparison of the shapes", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[3]
    ax.semilogx(q, i_s[both] - ref_log, color="C3", lw=1.2, label="measured - reference (SRM 3600 scale)")
    ax.semilogx(q, (i_s[both] / np.median(r_log[low]) - ref_log), color="C1", lw=0.8, ls="--",
                label="the same with the scale from 0.12-0.4 1/nm")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("excess (1/(m sr))")
    ax.set_xlabel("q (1/nm)")
    ax.set_title("3. The excess in absolute terms", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "srm_shape.png", dpi=130)

    bands = ((0.08, 0.12), (0.12, 0.2), (0.2, 0.4), (0.4, 0.8), (0.8, 1.2), (1.2, 2.0), (2.0, 2.5))
    summary = {
        "run": run_dir.name,
        "measured_over_table_linear": {f"{a}-{b}": float(np.median(r_lin[(q >= a) & (q < b)])) for a, b in bands},
        "measured_over_table_loglog": {f"{a}-{b}": float(np.median(r_log[(q >= a) & (q < b)])) for a, b in bands},
        "srm_over_gcl_measured_norm": {f"{a}-{b}": float(np.nanmedian(m_norm[(q >= a) & (q < b)])) for a, b in bands[1:]},
        "srm_over_gcl_reference_norm": {f"{a}-{b}": float(np.nanmedian(r_norm[(q >= a) & (q < b)])) for a, b in bands[1:]},
        "certificate_flat_background": {"scale": float(s_flat), "background_1_per_m_sr": float(b_flat),
                                        "residual_ratio": {f"{a}-{b}": float(np.median(r_flat[(q >= a) & (q < b)]))
                                                           for a, b in bands}},
        "table_points": int(sq.size), "table_q_range_1_per_nm": [float(sq.min()), float(sq.max())],
        "table_relative_uncertainty_column": "flat 5 % (third column / second)",
        "table_check": "all 59 rows equal the certificate's Table 1 (Q in 1/angstrom, intensity x 100: 1/(m sr))",
    }
    (OUT / "srm_shape.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k, v in summary.items():
        print(k, json.dumps(v) if isinstance(v, dict) else v)


if __name__ == "__main__":
    parser = ch.argument_parser(__doc__)
    parser.add_argument("--run-dir", type=Path, default=HERE / "work" / "output_q_rings",
                        help="the run folder whose summary.npy is read (written by q_scale_fits.py)")
    main(parser.parse_args().run_dir)
