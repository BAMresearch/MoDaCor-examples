"""NeXus files for drawing a mask per sample position in DAWN: summed frames of an isotropic scatterer.

The unshadowed region of each detector depends on where the sample sits: the Risse position is further from the
flight-tube entrance window than the coin-cell position, so its valid region is smaller. One mask per position and
detector is drawn by hand from an isotropic scatterer measured there: GC L (138040, 11 x 1 s) at the Risse position,
SRM 3600 (133767-133769, 3 x 5 x 0.1 s) at the coin-cell position.

Each file ``work/dawn_masks/<position>_<detector>_<specimen>.nxs`` holds:

- ``/entry/data`` (default plot): the summed frames in counts; pixels the detector flagged in any frame (negative or
  at least 2**31 counts) are -1, so a lower threshold of 0 in DAWN's masking tool masks them;
- ``/entry/isotropy_ratio``: each pixel divided by the median of the unmasked pixels at its q, after solid angle and
  polarisation (f = 0.99), on the calibrant-plane geometry of the position. For an isotropic scatterer it is 1
  everywhere, so a shadow shows as a region well below 1. NaN where masked or empty;
- ``/entry/beamline_mask``: the beamline ``.edf`` mask plus hot pixels from the dark scan, dilated by one pixel,
  plus the flagged pixels, 1 = masked, as a starting point (the files of 26 December call it ``pipeline_mask``);
- ``/entry/instrument/detector`` and ``/entry/instrument/beam``: distance, pixel sizes, beam centre and wavelength
  of the position's calibrant plane (provisional; untilted).

Usage: python prepare_dawn_masks.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import h5py
import numpy as np

import cosaxs_helpers as ch
from plot_mask_overlay import effective_mask, isotropy_ratio
from ring_check import summed_image

HERE = Path(__file__).resolve().parent
OUT = HERE / "work" / "dawn_masks"

# position: (specimen, file tag, scans as (subdir, scan))
POSITIONS = {
    "risse": ("GC L", "gcl", (("", 138040),)),
    "coin": ("SRM 3600", "srm3600", tuple(("day_one", s) for s in (133767, 133768, 133769))),
}
DETECTOR_NAMES = {"saxs": "Eiger2 4M (SAXS)", "waxs": "Pilatus3 2M (WAXS)"}


def nxdata(parent: h5py.Group, name: str, data: np.ndarray, **attrs: str) -> h5py.Group:
    group = parent.create_group(name)
    group.attrs.update({"NX_class": "NXdata", "signal": "data"})
    ds = group.create_dataset("data", data=data, compression="gzip", compression_opts=4)
    ds.attrs.update(attrs)
    return group


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write(prep: ch.Prepared, position: str, det: str) -> Path:
    specimen, tag, scans = POSITIONS[position]
    total, flagged, n_frames, exposure = np.zeros(ch.SHAPES[det]), np.zeros(ch.SHAPES[det], bool), 0, 0.0
    for subdir, scan in scans:
        image, bad = summed_image(subdir, scan, det)
        total += image
        flagged |= bad
        with h5py.File(ch.scan_path(subdir, scan, ch.DETECTORS[det]["file_suffix"]), "r") as f:
            n = f[ch.DETECTORS[det]["data"]].shape[0]
            n_frames += n
            exposure += n * float(f[ch.DETECTORS[det]["count_time"]][()])
    static, extra = effective_mask(prep, det, flagged)
    mask = static | extra
    ratio = isotropy_ratio(prep, det, total, mask, position=position)
    ratio = np.where(mask | (total <= 0), np.nan, ratio)
    frame = prep.frames[f"{det}_{position}"]
    row0, col0 = frame["beam_centre_px"]

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{position}_{det}_{tag}.nxs"
    with h5py.File(path, "w") as f:
        f.attrs.update({"default": "entry", "creator": f"MoDaCor-examples MAXIV/CoSAXS/prepare_dawn_masks.py @ {commit()}"})
        entry = f.create_group("entry")
        entry.attrs.update({"NX_class": "NXentry", "default": "data"})
        entry.create_dataset("title", data=f"{specimen}, {position} position, {DETECTOR_NAMES[det]}: summed frames for "
                                           "drawing a mask")
        nxdata(entry, "data", np.where(flagged, -1.0, total).astype(np.float32), units="counts",
               long_name=f"counts, sum of {n_frames} frames ({exposure:g} s); -1 = flagged by the detector")
        nxdata(entry, "isotropy_ratio", ratio.astype(np.float32),
               long_name="pixel / median of the unmasked pixels at its q (solid angle, polarisation f = 0.99 divided "
                         "out); 1 for an isotropic scatterer, < 1 in a shadow")
        nxdata(entry, "beamline_mask", mask.astype(np.uint8),
               long_name="beamline mask: 1 = masked (beamline .edf + dark hot pixels, dilated 1 px, + flagged)")
        instrument = entry.create_group("instrument")
        instrument.attrs["NX_class"] = "NXinstrument"
        detector = instrument.create_group("detector")
        detector.attrs["NX_class"] = "NXdetector"
        detector.create_dataset("description", data=DETECTOR_NAMES[det])
        for name, value, units in (("distance", frame["det_z"], "m"), ("x_pixel_size", frame["pixel_fast"], "m"),
                                   ("y_pixel_size", frame["pixel_slow"], "m"), ("beam_center_x", col0, "pixel"),
                                   ("beam_center_y", row0, "pixel")):
            detector.create_dataset(name, data=float(value)).attrs["units"] = units
        detector.create_dataset("geometry_note", data=(
            f"calibrant plane of the {position} position (provisional, untilted); beam centre zero-based, "
            "x along the fast axis (columns), y along the slow axis (rows)"))
        beam = instrument.create_group("beam")
        beam.attrs["NX_class"] = "NXbeam"
        beam.create_dataset("incident_wavelength", data=float(frame["wavelength"]) * 1e10).attrs["units"] = "angstrom"
        sample = entry.create_group("sample")
        sample.attrs["NX_class"] = "NXsample"
        sample.create_dataset("name", data=specimen)
        sample.create_dataset("scans", data=", ".join(f"{s}" + (f" ({d})" if d else "") for d, s in scans))
    low = ~mask & (ratio < 0.9)
    print(f"{path.name}: {n_frames} frames, {exposure:g} s; median {np.median(total[~mask]):.0f} counts per unmasked "
          f"pixel; masked {mask.mean():.1%}; unmasked below 0.9 of the median: {low.sum() / (~mask).sum():.1%}")
    return path


def main() -> None:
    ch.argument_parser(__doc__).parse_args()
    prep = ch.prepare(HERE / "work", labels=[])
    for position in POSITIONS:
        for det in ("waxs", "saxs"):
            write(prep, position, det)


if __name__ == "__main__":
    main()
