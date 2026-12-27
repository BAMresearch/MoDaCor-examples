"""Does the mask cover every shadowed region? GC L's summed detector frames with the mask laid over them.

GC L (138040, 11 x 1 s, Risse position) scatters isotropically and strongly, so shadows of the beamstop, the flight
tube and the cell holder show as dark regions. The overlay is the mask the pipeline applies to every frame at the
Risse position: the static mask (beamline ``.edf``, hot pixels from the dark scan and the mask drawn for the Risse
position), dilated by one pixel as the ``dilate_mask`` step does, plus pixels the detector flagged in these frames
(negative or at least 2**31 counts); ``--beamline-mask`` leaves the drawn mask out, as before 26 December
(``..._beamline_mask.png``). Writes ``work/mask_check/gcl_<detector>_mask_overlay.png``: the whole detector with and without the mask (top), and the
same as a ratio to the azimuthal median at each q (bottom). For an isotropic scatterer that ratio is 1 everywhere
once the solid angle and the polarisation (f = 0.99, provisional) are divided out, so an unmasked shadow shows as a
region well below 1. The ratio uses the calibrant-plane geometry of the Risse position, where GC L was measured. In the
ratio panels masked pixels are dark grey rather than coloured (the beam is off-centre, so a shadowed pixel often shares
its q with unshadowed ones and would otherwise show as a ratio near 0), and pixels whose q no unmasked pixel reaches have
no reference and are light grey rather than white, which on this colour scale would read as a ratio of 1.

``--compare`` also writes ``work/mask_check/<detector>_isotropy_compare.png``: the same ratio for GC L, CeO2, the dry
empty cell, Cell 6 and the empty beam side by side, to see whether a shadow is the same in every measurement (the
ratio is only a shadow test for isotropic scatterers: rings and textured peaks of the cells show up in it too, and
the empty beam's air scattering does not come from the sample plane).

Usage: python plot_mask_overlay.py [--scan 138040] [--detector waxs] [--compare] [--beamline-mask]
"""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib
import numpy as np
from scipy.ndimage import binary_dilation

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch

import cosaxs_helpers as ch
from ring_check import summed_image

HERE = Path(__file__).resolve().parent
OUT = HERE / "work" / "mask_check"


def effective_mask(prep: ch.Prepared, det: str, flagged: np.ndarray,
                   position: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The static mask dilated by one pixel (square footprint), and the pixels flagged in the raw frames.

    With ``position`` the static mask includes the mask drawn for that position (what the pipeline applies);
    without, it is the beamline ``.edf`` mask plus hot pixels only.
    """
    with h5py.File(prep.masks[det if position is None else f"{det}_{position}"], "r") as f:
        static = f["entry/mask/mask"][()].astype(bool)
    return binary_dilation(static, structure=np.ones((3, 3), bool)), flagged & ~static


def isotropy_ratio(prep: ch.Prepared, det: str, image: np.ndarray, mask: np.ndarray,
                   polarisation_fraction: float = 0.99, q_step: float | None = None,
                   position: str = "risse") -> np.ndarray:
    """Each pixel divided by the median of the unmasked pixels at its q, after solid angle and polarisation."""
    geo = ch.independent_geometry(prep.frames[f"{det}_{position}"], ch.SHAPES[det])
    corrected = image / (geo["omega"] * geo["polarisation"](polarisation_fraction))
    q = geo["q"]
    step = q_step or (0.002 if det == "saxs" else 0.05)
    index = np.floor(q / step).astype(int)
    good = ~mask & (image > 0)
    order = np.argsort(index[good], kind="stable")
    idx, val = index[good][order], corrected[good][order]
    starts = np.r_[0, np.flatnonzero(np.diff(idx)) + 1]
    medians = np.full(index.max() + 1, np.nan)
    for a, b in zip(starts, np.r_[starts[1:], idx.size]):
        if b - a >= 20:
            medians[idx[a]] = np.median(val[a:b])
    return corrected / medians[index]


MASKED_GREY = "#4d4d4d"
NO_REFERENCE_GREY = "#d0d0d0"


def ratio_colormap() -> matplotlib.colors.Colormap:
    """Diverging blue-white-red around 1, with pixels that have no reference median (NaN) in light grey."""
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(NO_REFERENCE_GREY)
    return cmap


def show_ratio(ax: plt.Axes, ratio: np.ndarray, mask: np.ndarray | None, vmin: float, vmax: float):
    """The ratio image; with ``mask``, masked pixels are drawn opaque dark grey instead of their ratio."""
    shown = ratio if mask is None else np.where(mask, np.nan, ratio)
    im = ax.imshow(shown, cmap=ratio_colormap(), vmin=vmin, vmax=vmax, interpolation="nearest", origin="upper")
    if mask is not None:
        ax.imshow(np.where(mask, 1.0, np.nan), cmap=ListedColormap([MASKED_GREY]), interpolation="nearest",
                  origin="upper")
    return im


def ratio_legend(ax: plt.Axes, with_mask: bool) -> None:
    handles = [Patch(color=MASKED_GREY, label="masked")] if with_mask else []
    handles.append(Patch(color=NO_REFERENCE_GREY, label="no unmasked pixel at this q"))
    ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.9)


COMPARE = {"GC L 138040": 138040, "CeO2 138039": 138039, "dry empty cell 140549": 140549, "Cell 6 138261": 138261,
           "empty beam 138048": 138048}


def compare(prep: ch.Prepared, det: str, position: str | None = "risse") -> Path:
    """The isotropy ratio of several Risse-position measurements side by side, masked pixels in dark grey."""
    fig, axes = plt.subplots(1, len(COMPARE), figsize=(4.6 * len(COMPARE), 4.8), constrained_layout=True)
    for ax, (name, scan) in zip(axes, COMPARE.items()):
        image, flagged = summed_image("", scan, det)
        static, extra = effective_mask(prep, det, flagged, position)
        mask = static | extra
        rim = show_ratio(ax, isotropy_ratio(prep, det, image, mask), mask, 0.6, 1.4)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    ratio_legend(axes[0], with_mask=True)
    fig.colorbar(rim, ax=axes, shrink=0.85, label="pixel / azimuthal median at its q")
    fig.suptitle(f"{det.upper()}: ratio to the azimuthal median at each q (solid angle and polarisation divided out); "
                 "masked pixels dark grey", x=0.01, ha="left", fontsize=11)
    out = OUT / f"{det}_isotropy_compare{'_beamline_mask' if position is None else ''}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> None:
    parser = ch.argument_parser(__doc__)
    parser.add_argument("--scan", type=int, default=138040,
                        help="scan number of the isotropic scatterer whose summed frames are shown; 138040 is GC L")
    parser.add_argument("--detector", default="waxs", choices=("saxs", "waxs"), help="the detector to show")
    parser.add_argument("--compare", action="store_true", help="also compare the ratio across measurements")
    parser.add_argument("--beamline-mask", action="store_true",
                        help="the beamline .edf mask and hot pixels only, without the mask drawn for the position")
    args = parser.parse_args()
    prep = ch.prepare(HERE / "work", labels=[])
    image, flagged = summed_image("", args.scan, args.detector)
    position = None if args.beamline_mask else "risse"
    static, extra = effective_mask(prep, args.detector, flagged, position)
    mask = static | extra
    with h5py.File(ch.scan_path("", args.scan, ch.DETECTORS[args.detector]["file_suffix"]), "r") as f:
        n = f[ch.DETECTORS[args.detector]["data"]].shape[0]

    shown = np.where(image > 0, image, np.nan)
    lo, hi = np.nanpercentile(shown[~mask], [1, 99.9])
    norm = LogNorm(vmin=max(lo, 0.5), vmax=hi)
    grey = plt.get_cmap("gray").copy()
    grey.set_bad("#000000")
    overlay = ListedColormap(["#d62728"])

    ratio = isotropy_ratio(prep, args.detector, image, mask)
    fig, grid = plt.subplots(2, 2, figsize=(16, 15), constrained_layout=True)
    axes = grid[0]
    for ax, with_mask in zip(axes, (True, False)):
        im = ax.imshow(shown, cmap=grey, norm=norm, interpolation="nearest", origin="upper")
        if with_mask:
            ax.imshow(np.where(mask, 1.0, np.nan), cmap=overlay, alpha=0.4, interpolation="nearest", origin="upper")
            ax.set_title(f"with the mask (red, 40 % opaque): {mask.mean():.1%} of the pixels", loc="left", fontsize=10)
        else:
            ax.set_title("without the mask", loc="left", fontsize=10)
        ax.set_xlabel("column (fast axis)")
        ax.set_ylabel("row (slow axis)")
    fig.colorbar(im, ax=axes, shrink=0.8, label=f"counts, sum of {n} frames (log scale)")
    for ax, with_mask in zip(grid[1], (True, False)):
        rim = show_ratio(ax, ratio, mask if with_mask else None, 0.8, 1.2)
        if with_mask:
            ax.set_title("ratio to the azimuthal median at each q, unmasked pixels only", loc="left", fontsize=10)
        else:
            ax.set_title("ratio to the azimuthal median at each q, every pixel (shadows show blue)", loc="left",
                         fontsize=10)
        ratio_legend(ax, with_mask)
        ax.set_xlabel("column (fast axis)")
        ax.set_ylabel("row (slow axis)")
    fig.colorbar(rim, ax=grid[1], shrink=0.8, label="pixel / azimuthal median at its q (after solid angle, polarisation)")
    low = ~mask & (ratio < 0.9)
    print(f"unmasked pixels below 0.9 of their q's median: {int(low.sum())} ({low.sum() / (~mask).sum():.2%} of unmasked)")
    fig.suptitle(f"GC L, scan {args.scan}, {args.detector.upper()} ({'Pilatus' if args.detector == 'waxs' else 'Eiger'}): does the mask cover the shadows?\n"
                 f"mask = static mask (.edf + dark hot pixels{'' if position is None else ' + drawn for the Risse position'}) dilated by 1 px, plus {int(extra.sum())} pixels "
                 f"flagged in these frames", x=0.01, ha="left", fontsize=11)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"gcl_{args.detector}_mask_overlay{'_beamline_mask' if position is None else ''}.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    if args.compare:
        print(compare(prep, args.detector, position))
    print(f"{out}: {n} frames, masked {mask.mean():.2%} (static dilated {static.mean():.2%}, flagged extra {int(extra.sum())})")


if __name__ == "__main__":
    main()
