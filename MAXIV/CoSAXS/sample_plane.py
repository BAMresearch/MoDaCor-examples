"""Where along the beam does a cell's electrode sit? From the Al (111) ring of its current collector.

The Risse cell has, upstream to downstream: PEEK | adhesive | PET | 300 nm Al | (steel spring, spacer, sodium and
two glass-fibre separators, all with a hole, out of the beam) | active material | carbon-coated Al foil (10 µm Al) |
300 nm Al | PET | adhesive | PEEK (maintainer, 26 Dec 2026). The rolled 10 µm foil lies directly behind the active
material, so its sharp, textured Al (111) ring marks the plane of the electrode. The dry empty cell has no electrode
and no such ring; the two 300 nm window coatings give only a weak, broad Al (111) from two other planes.

On the calibrant-plane geometry of the Risse position (WAXS distance from CeO2 138039), the ring's position gives the
distance from the scatterer to the detector, tan(2θ_measured) / tan(2θ_expected) times the calibrated distance; the
difference is the sample plane's offset along the beam, positive downstream (towards the detectors), the sign of
MoDaCor's sample_z. The same offset holds for SAXS, because the two detectors do not move relative to each other.

The expected q uses a nominal lattice parameter for pure aluminium at room temperature (``AL_A_NM``); the foil's
alloy and its residual stress are not known and are taken to shift it by far less than the 1 % observed. Writes
``work/sample_plane/sample_plane.json``; ``cosaxs_helpers.SAMPLE_Z_M`` carries the adopted value.

Usage: python sample_plane.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import cosaxs_helpers as ch
from ring_check import fit_ring, summed_image

HERE = Path(__file__).resolve().parent
OUT = HERE / "work" / "sample_plane"
AL_A_NM = 0.40495  # nominal, pure Al at room temperature
CELLS = {"cell6": ("", 138261)}  # manifest label: (subdirectory, scan); every frame of the scan is summed


def two_theta(q: float, wavelength_nm: float) -> float:
    return 2 * np.arcsin(q * wavelength_nm / (4 * np.pi))


def implied_sample_z(q_measured: float, q_expected: float, frame: dict) -> float:
    """Sample-plane offset (m, positive downstream) that moves a ring seen at q_measured to q_expected."""
    lam = frame["wavelength"] * 1e9
    distance = frame["det_z"] * np.tan(two_theta(q_measured, lam)) / np.tan(two_theta(q_expected, lam))
    return float(frame["det_z"] - distance)


def al111_fit(image: np.ndarray, mask: np.ndarray, frame: dict) -> dict:
    q = ch.independent_geometry(frame, ch.SHAPES["waxs"])["q"]
    q_expected = 2 * np.pi * np.sqrt(3) / AL_A_NM
    # A window wide enough for the nominal position and a shift of a few per cent.
    fit = fit_ring(q[~mask], image[~mask], q_expected * 0.99, half_width=0.025 * q_expected, n_bins=200)
    if fit is None:
        raise RuntimeError("no Al (111) ring found")
    return {"q_expected": q_expected, "q_fit": fit["q_fit"], "q_sigma": fit["q_sigma"],
            "fwhm_rel": 2.355 * fit["width"] / fit["q_fit"], "relative_residual": fit["q_fit"] / q_expected - 1}


def main() -> None:
    ch.argument_parser(__doc__).parse_args()
    import h5py

    prep = ch.prepare(HERE / "work", labels=[])
    calibrant_plane = prep.frames["waxs_risse"]
    with h5py.File(prep.masks["waxs_risse"], "r") as f:
        static = f["entry/mask/mask"][()].astype(bool)
    result = {"al_lattice_parameter_nm": AL_A_NM, "waxs_distance_calibrant_plane_m": calibrant_plane["det_z"],
              "cells": {}}
    for label, (subdir, scan) in CELLS.items():
        image, bad = summed_image(subdir, scan, "waxs")
        mask = static | bad
        before = al111_fit(image, mask, calibrant_plane)
        z = implied_sample_z(before["q_fit"], before["q_expected"], calibrant_plane)
        adopted = ch.SAMPLE_Z_M.get(label, 0.0)
        after = al111_fit(image, mask, ch.frame_at_sample(calibrant_plane, adopted))
        result["cells"][label] = {
            "scan": scan, "calibrant_plane": before, "implied_sample_z_m": z, "adopted_sample_z_m": adopted,
            "on_adopted_plane": after,
            "saxs_q_scale_change_rel": -z / ch.RING_DISTANCE_M[("saxs", "risse")],
        }
        print(f"{label} ({scan}): Al(111) at {before['q_fit']:.3f} 1/nm on the calibrant plane "
              f"({100 * before['relative_residual']:+.2f} %), implied sample_z {1e3 * z:+.2f} mm; "
              f"adopted {1e3 * adopted:+.2f} mm -> {after['q_fit']:.3f} 1/nm ({100 * after['relative_residual']:+.3f} %)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample_plane.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
