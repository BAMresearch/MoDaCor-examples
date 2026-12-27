"""CoSAXS (MAX IV) operando electrochemistry: preparation helpers for the M2 prototype.

The helpers only select, reshape and summarise; they hide no correction. They

- read the beamline ``.poni`` files and write MoDaCor detector frames as small HDF5 calibration artefacts;
- convert the beamline ``.edf`` masks losslessly and add hot pixels found in a dark scan;
- write one compact MoDaCor-facing HDF5 file per measurement: the selected detector frames (copied, unchanged),
  count times, the dark-corrected monitors broadcast to ``(N, 1, 1)``, and the transmission with its uncertainty
  sources kept apart.

Conventions and provisional choices are listed in ``PROVISIONAL`` and written into every output file, so a result
can always be traced back to them. See the project plan (revision 4, not in this repository), §2, §4, §5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  (registers the bitshuffle filter the Eiger files need)
import numpy as np

HERE = Path(__file__).resolve().parent


class _HelpFormatter(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    """Keeps the docstring's layout and shows each option's default, unless it is None or False (a switch)."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        if action.default is None or action.default is False:
            return action.help
        return super()._get_help_string(action)


def argument_parser(doc: str | None) -> argparse.ArgumentParser:
    """The command-line parser of a script in this example: ``--help`` shows the script's docstring (what the
    script is for, what it reads and writes, how long it takes) and every option with its help and default."""
    return argparse.ArgumentParser(description=doc, formatter_class=_HelpFormatter)


# The data folder, laid out as the beamline wrote it (raw/, raw/day_one/, process/). By default the example's own
# collection in data/ (the scans this example reads; see data-manifest.json); set COSAXS_DATA to use the full
# beamtime folder instead.
DATA = Path(os.environ.get("COSAXS_DATA", HERE / "data"))
RAW = DATA / "raw"
PROCESS = DATA / "process"

DETECTORS = {
    "saxs": {"file_suffix": "_eiger", "data": "entry/instrument/eiger/data", "count_time": "entry/instrument/eiger/count_time"},
    "waxs": {"file_suffix": "_pilatus", "data": "entry/instrument/pilatus/data", "count_time": "entry/instrument/pilatus/exptime"},
}
PONI_FILES = {"saxs": PROCESS / "scan-133766_Eiger_3p5m.poni", "waxs": PROCESS / "scan-133760_Pilatus.poni"}
EDF_MASKS = {"saxs": PROCESS / "scan-133766_Eiger_3p5m.edf", "waxs": PROCESS / "scan-133760_Pilatus.edf"}
# Masks drawn by hand in DAWN per detector and sample position (maintainer, 26 Dec; import_dawn_masks.py): the
# unshadowed region depends on where the sample sits, and at the Risse position the WAXS shadow reaches far inside
# the beamline mask. Not yet in the published data release (version 1.0.0); without them the beamline mask is used.
DRAWN_MASKS = {(det, position): DATA / "masks" / f"{det}_{position}_drawn_mask.h5"
               for det in ("saxs", "waxs") for position in ("coin", "risse")}
SHAPES = {"saxs": (2162, 2068), "waxs": (1475, 1679)}

# Monitor dark offsets per beam period (plan §1): i0 from 133770 (day one) and 138045 (day two); i_t about -8e-5.
DARK_I0 = {"P1": -0.0162, "P2a": -0.0162, "P2b": -0.0162, "P3": -0.0153}
DARK_IT = -8e-5

# Elemental composition by mass fraction, for the scattered-photon factor c (plan §5, "Which transmission").
CARBON = {"C": 1.0}
ELECTROLYTE = {"NaPF6": 0.128, "C3H3FO3": 0.05, "C3H4O3": 0.411, "C4H6O3": 0.411}  # assumed 1 M NaPF6, FEC
ENERGY_KEV = 18.0

PROVISIONAL = {
    "monitor_units": (
        "The PandA records mean analogue levels. They are declared as count/s, a relative incident rate, so that the "
        "pipeline's units close as at I22. The unknown gain is absorbed into the SRM 3600 scale factor."
    ),
    "dark_offsets": "Subtracted per period (plan §5, provisional).",
    "p2_reference": "P2a uses the P1 empty-beam ratio with a 0.5 % transfer uncertainty (plan §5, provisional).",
    "scattered_photon_factor": (
        "T_a = T_d * c with c = T_d**-(1 - mu_photo/mu_total) for the material in the beam (xraylib), assuming the "
        "2 mm beamstop diode catches no scattered photons; 30 % of (c - 1) as uncertainty. For cells, c covers the "
        "content only (T_content = T_d,cell / T_d,empty cell); the windows get c = 1."
    ),
    "geometry": (
        "Day-one .poni beam centres and pixel sizes, zero tilts; each detector's distance at each sample position from "
        "its own calibrant rings (22 Dec). The lab origin of a position is its calibrant plane; a measurement whose "
        "scatterer sits elsewhere along the beam carries that offset as /entry/sample/transformations/sample_z "
        "(positive downstream), the same for SAXS and WAXS."
    ),
    "detector_basis": (
        "Fast axis horizontal (lab -x), slow axis vertical (lab -y). Only magnitudes and the horizontal axis matter "
        "for the M2 run (polarisation); handedness is tested later (plan §4)."
    ),
}


# ----------------------------------------------------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Measurement:
    """One measurement: frames selected from one or more scans, with its role in the correction."""

    label: str
    role: str  # sample | empty_cell | empty_beam | standard
    scans: tuple[tuple[str, int, tuple[int, ...] | None], ...]  # (subdirectory, scan, frame indices or None = all)
    period: str
    position: str  # risse | coin
    thickness_m: float | None = None
    thickness_source: str | None = None
    material: dict[str, float] | None = None  # mass fractions, for the scattered-photon factor
    note: str = ""
    # Sample plane along the beam, relative to the calibrant plane of its position (m, positive downstream). It is
    # written as the NeXus translation /entry/sample/transformations/sample_z, which both detectors' geometry reads.
    sample_z_m: float = 0.0
    sample_z_source: str = "assumed: the calibrant plane of its position"


# Sample planes measured so far (sample_plane.py, 26 Dec 2026): Cell 6's electrode from the Al (111) ring of its 10 µm
# current collector, 26.572 1/nm on the calibrant-plane geometry against 26.874 1/nm for a nominal a = 0.40495 nm.
# Provisional until the cell and calibrant positions are measured in the lab (January 2027) and triangulated at the
# next beamtime. About +-0.5 mm: the WAXS q scale (0.07 %), the beam centre (half a pixel on a 40 degree arc) and the
# foil's unknown alloy and stress.
SAMPLE_Z_M = {"cell6": 0.0055}
SAMPLE_Z_SOURCE = {
    "cell6": ("Al (111) of the 10 um current collector, directly behind the active material, on the day-two "
              "calibrant-plane WAXS geometry (sample_plane.py, 26 Dec 2026); provisional until measured in the lab"),
}


def frames(n: int, start: int = 0) -> tuple[int, ...]:
    return tuple(range(start, start + n))


MANIFEST: dict[str, Measurement] = {
    "cell6": Measurement(
        "cell6", "sample", (("", 138261, frames(5)),), "P3", "risse",
        material=ELECTROLYTE, sample_z_m=SAMPLE_Z_M["cell6"], sample_z_source=SAMPLE_Z_SOURCE["cell6"],
        note="Cell 6, run '4-sod-800' (sodiation, 800 mA/g), 9 Dec 16:39 UTC; 0.1 s frames.",
    ),
    "empty_cell": Measurement(
        "empty_cell", "empty_cell", (("", 140549, frames(20)),), "P3", "risse",
        note=("Empty Risse cell, dry; valid for all three Risse cells (maintainer). Its frames are subtracted pixel by "
              "pixel from a cell's, so they take that cell's geometry; its own sample plane is not used."),
    ),
    "empty_beam_p3": Measurement("empty_beam_p3", "empty_beam", (("", 138048, frames(20)),), "P3", "risse"),
    "gcl": Measurement(
        "gcl", "standard", (("", 138040, None),), "P3", "risse",
        thickness_m=1.0e-3, thickness_source="GC L, 1.0 mm (maintainer)", material=CARBON,
        note="GC L, ascan in y, 11 x 1 s; all points on the specimen (T_d = 0.935).",
    ),
    "srm3600": Measurement(
        "srm3600", "standard", tuple(("day_one", s, None) for s in (133767, 133768, 133769)), "P2a", "coin",
        thickness_m=1.055e-3, thickness_source="NIST SRM 3600 coupon, 1.055 mm (certificate)", material=CARBON,
        note="SRM 3600, 3 x 5 x 0.1 s, coin-cell position.",
    ),
    "empty_beam_p1": Measurement(
        "empty_beam_p1", "empty_beam", (("day_one", 133749, None),), "P1", "coin",
        note=("One 0.1 s frame before the slit alignment: the SAXS background of the SRM 3600. It is the only P1 empty "
              "beam with Eiger data; its Pilatus ran at 12.4 keV with a 6.2 keV threshold."),
    ),
}
# Monitor-only measurements, for transmission references (detector files may be missing).
MONITOR_REFERENCES: dict[str, Measurement] = {
    "empty_beam_p1_monitors": Measurement(
        "empty_beam_p1_monitors", "empty_beam", tuple(("day_one", s, None) for s in (133743, 133744, 133746, 133747, 133748, 133749)),
        "P1", "coin", note="Six single 0.1 s frames before the slit alignment (133745 does not exist)."),
    "empty_beam_p3_monitors": Measurement(
        "empty_beam_p3_monitors", "empty_beam", (("", 138048, None),), "P3", "risse", note="All 100 frames of 138048."),
}
# Which empty beam sets the transmission reference of each period, and the extra transfer uncertainty.
PERIOD_REFERENCE = {
    "P1": ("empty_beam_p1_monitors", 0.0),
    "P2a": ("empty_beam_p1_monitors", 0.005),
    "P2b": ("empty_beam_p1_monitors", 0.005),
    "P3": ("empty_beam_p3_monitors", 0.0),
}
# Ratio steps inside a period (plan §5, maintainer's rule of 22 Dec): not corrected; frames on the far side of the step
# from their reference carry the step as an extra relative uncertainty on T (and so on N), one shared source.
STEP_EVENTS = {"P2b": ("cell5_event", 0.0083)}
CELL5_STEP = 0.0083
DARK_SCAN = ("", 140550)

# Bump when the preprocessing logic changes: it is part of every file's fingerprint.
PREPROCESS_VERSION = "m2.4"

# Detector distances. The beamline .poni files (day one) give the distance at the coin-cell position; the SAXS one
# was calibrated on the day-one silver behenate AgBh 133766, which reads d001 = 5.949 nm on the LaB6-calibrated WAXS
# (1.9 % above the nominal 5.838 nm), so it is about 1.8 % short. The prototype therefore takes each detector's
# distance at each sample position from its own calibrant rings (ring_check.py), with the silver behenate
# d-spacings measured on WAXS (agbeh_waxs_check.py; day two AgBeh 138044: 5.846 nm), as computed by
# q_scale_fits.ring_distances (22 Dec). The coin-cell position then lies 12.4 mm (SAXS) and 16.6 mm (WAXS) downstream
# of the Risse position, consistent with the maintainer's "at least 16.4 mm" to 0.12 % of the SAXS distance.
PONI_DISTANCE_M = {"saxs": 3.42999, "waxs": 0.43918}
RING_DISTANCE_M = {("saxs", "coin"): 3.49322, ("saxs", "risse"): 3.5056,
                   ("waxs", "coin"): 0.43909, ("waxs", "risse"): 0.45572}


def ring_offsets(position: str) -> tuple[tuple[str, float], ...]:
    """Offsets from the .poni distance to the ring-calibrated distance at a sample position, per detector."""
    return tuple((det, round(RING_DISTANCE_M[(det, position)] - PONI_DISTANCE_M[det], 5)) for det in ("saxs", "waxs"))


@dataclass(frozen=True)
class Variant:
    """Settings that change the prepared inputs. The baseline is the agreed provisional set (plan revision 4).

    Diagnostic variants change one thing at a time; every derived file is named by a fingerprint of its inputs, so a
    variant never overwrites the baseline's files.
    """

    name: str = "baseline"
    scattered_photon_factor: bool = True  # apply c to standards and the cell content
    # Distance offsets from the .poni, per detector: ring-calibrated by default (22 Dec); the first prototype used
    # the .poni at the coin-cell position and +13 mm at the Risse position (see diagnostics.PONI_GEOMETRY).
    risse_offsets_m: tuple[tuple[str, float], ...] = ring_offsets("risse")
    coin_offsets_m: tuple[tuple[str, float], ...] = ring_offsets("coin")
    background_scale: tuple[tuple[str, float], ...] = ()  # (label, k): multiply a measurement's N by k (diagnostic)
    source_substitutions: tuple[tuple[str, str], ...] = ()  # (source reference, measurement label) for the runner
    # The SRM 3600's background: the day-two empty beam (maintainer, 22 Dec: the P1 frame over-subtracts at low q).
    srm_background: str = "empty_beam_p3"

    # Sample planes replacing the manifest's, per measurement label (diagnostic), e.g. (("cell6", 0.0),).
    sample_z_overrides_m: tuple[tuple[str, float], ...] = ()

    def offset(self, det: str, position: str) -> float:
        return dict(self.risse_offsets_m if position == "risse" else self.coin_offsets_m)[det]

    def sample_z(self, label: str) -> float:
        return dict(self.sample_z_overrides_m).get(label, MANIFEST[label].sample_z_m)


def fingerprint(settings: Any) -> str:
    """Short, stable hash of JSON-serialisable settings: the name of a derived file."""
    return hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:10]


def scan_path(subdir: str, scan: int, suffix: str = "") -> Path:
    return (RAW / subdir if subdir else RAW) / f"scan-{scan}{suffix}.h5"


# ----------------------------------------------------------------------------------------------------------------
# Geometry from .poni
# ----------------------------------------------------------------------------------------------------------------


def read_poni(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#") or ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        out[key] = json.loads(value) if key == "Detector_config" else value
    for key in ("Distance", "Poni1", "Poni2", "Rot1", "Rot2", "Rot3", "Wavelength"):
        out[key] = float(out[key])
    return out


def poni_to_frame(poni: dict[str, Any], sample_z_offset_m: float = 0.0) -> dict[str, Any]:
    """Translate an untilted pyFAI geometry into MoDaCor's explicit detector frame.

    pyFAI measures Poni1 (slow, rows) and Poni2 (fast, columns) from the outer corner of pixel (0, 0), with pixel
    centres at (i + 0.5) * pitch; MoDaCor's PixelCoordinates3D uses the same centre convention. With the fast axis
    along lab -x and the slow axis along lab -y, the corner of pixel (0, 0) sits at (+Poni2, +Poni1, Distance)
    relative to the beam's intersection with the detector plane. A sample moved upstream by ``sample_z_offset_m``
    sees the detector that much further away.
    """
    if any(abs(poni[k]) > 0 for k in ("Rot1", "Rot2", "Rot3")):
        raise NotImplementedError("Only untilted .poni geometries are converted in the M2 prototype.")
    config = poni["Detector_config"]
    if int(config.get("orientation", 3)) != 3:
        # pyFAI orientation 3 is its default (no flip); the corner and basis below were derived for it only.
        raise NotImplementedError(f"pyFAI detector orientation {config.get('orientation')} is not supported.")
    pitch_slow, pitch_fast = float(config["pixel1"]), float(config["pixel2"])
    return {
        "det_z": poni["Distance"] + sample_z_offset_m,
        "det_x": poni["Poni2"],
        "det_y": poni["Poni1"],
        "pixel_slow": pitch_slow,
        "pixel_fast": pitch_fast,
        "wavelength": poni["Wavelength"],
        "basis_fast": (-1.0, 0.0, 0.0),
        "basis_slow": (0.0, -1.0, 0.0),
        "basis_normal": (0.0, 0.0, 1.0),
        "beam_centre_px": (poni["Poni1"] / pitch_slow - 0.5, poni["Poni2"] / pitch_fast - 0.5),  # zero-based centres
        "max_shape": tuple(config["max_shape"]),
    }


def frame_at_sample(frame: dict[str, Any], sample_z_m: float) -> dict[str, Any]:
    """The frame as seen from a sample moved ``sample_z_m`` downstream of the lab origin (the calibrant plane)."""
    return frame | {"det_z": frame["det_z"] - sample_z_m}


def write_sample_plane(sample: h5py.Group, sample_z_m: float, source: str) -> None:
    """The sample's position along the beam as a NeXus NXtransformations chain of one translation."""
    tr = sample.create_group("transformations")
    tr.attrs["NX_class"] = "NXtransformations"
    ds = tr.create_dataset("sample_z", data=float(sample_z_m))
    ds.attrs.update({"units": "m", "transformation_type": "translation", "vector": np.array([0.0, 0.0, 1.0]),
                     "depends_on": ".", "source": source,
                     "description": "sample plane relative to the calibrant plane of its position, along the beam"})
    sample.create_dataset("depends_on", data="/entry/sample/transformations/sample_z")


def independent_geometry(frame: dict[str, Any], shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Per-pixel geometry from the frame by the textbook untilted formulas, independent of MoDaCor's modules.

    Returns q (1/nm), 2theta (rad), cos^2 of the azimuth from the horizontal (sign-free, so it tests the horizontal
    axis without depending on handedness), the solid angle (sr) and the polarisation factor for a horizontal
    linear fraction f (callable).
    """
    rows, cols = np.indices(shape, dtype=np.float64)
    y = (rows + 0.5) * frame["pixel_slow"] - frame["det_y"]  # vertical offset from the beam, sign irrelevant here
    x = (cols + 0.5) * frame["pixel_fast"] - frame["det_x"]  # horizontal offset
    dist = frame["det_z"]
    r2 = x**2 + y**2
    two_theta = np.arctan2(np.sqrt(r2), dist)
    q = 4 * np.pi / (frame["wavelength"] * 1e9) * np.sin(two_theta / 2)
    cos2_psi = np.divide(x**2, r2, out=np.ones_like(r2), where=r2 > 0)
    omega = frame["pixel_fast"] * frame["pixel_slow"] * dist / (dist**2 + r2) ** 1.5

    def polarisation(f: float) -> np.ndarray:
        s2 = np.sin(two_theta) ** 2
        return f * (1 - s2 * cos2_psi) + (1 - f) * (1 - s2 * (1 - cos2_psi))

    return {"q": q, "two_theta": two_theta, "cos2_psi": cos2_psi, "omega": omega, "polarisation": polarisation}


def write_geometry(path: Path, frame: dict[str, Any], provenance: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        tr = f.create_group("entry/instrument/detector/transformations")
        for key in ("det_z", "det_x", "det_y"):
            tr.create_dataset(key, data=frame[key]).attrs["units"] = "m"
        det = f["entry/instrument/detector"]
        det.create_dataset("x_pixel_size", data=frame["pixel_fast"]).attrs["units"] = "m"
        det.create_dataset("y_pixel_size", data=frame["pixel_slow"]).attrs["units"] = "m"
        beam = f.create_group("entry/sample/beam")
        beam.create_dataset("incident_wavelength", data=frame["wavelength"]).attrs["units"] = "m"
        f["entry"].attrs["provenance"] = json.dumps(provenance | {"frame": {k: v for k, v in frame.items()}})
    return path


# ----------------------------------------------------------------------------------------------------------------
# Masks
# ----------------------------------------------------------------------------------------------------------------


def read_edf_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Read a pyFAI binary mask (EDF, 512-byte header, unsigned byte, nonzero = masked)."""
    raw = Path(path).read_bytes()
    header = raw[:512].decode("ascii", errors="replace")
    if "UnsignedByte" not in header or "masked_value = nonzero" not in header:
        raise ValueError(f"Unexpected EDF mask header in {path}.")
    data = np.frombuffer(raw[512:], dtype=np.uint8)
    if data.size != shape[0] * shape[1]:
        raise ValueError(f"EDF mask {path} has {data.size} values, expected {shape}.")
    return data.reshape(shape) != 0


def hot_pixels(detector: str, n_frames: int = 200, max_counts_per_frame: float = 0.05) -> tuple[np.ndarray, dict]:
    """Pixels that count with the beam off: more than ``max_counts_per_frame`` on average over a dark scan."""
    subdir, scan = DARK_SCAN
    spec = DETECTORS[detector]
    total = np.zeros(SHAPES[detector], dtype=np.float64)
    with h5py.File(scan_path(subdir, scan, spec["file_suffix"]), "r") as f:
        dset = f[spec["data"]]
        for start in range(0, n_frames, 10):  # in blocks: 200 Eiger frames as float64 would need 7 GB
            block = dset[start:min(start + 10, n_frames)].astype(np.float64)
            total += np.where((block < 0) | (block >= 2**31), 0.0, block).sum(axis=0)
    hot = total > max_counts_per_frame * n_frames
    return hot, {"dark_scan": scan, "frames": n_frames, "threshold_counts_per_frame": max_counts_per_frame,
                 "hot_pixels": int(hot.sum())}


def read_drawn_mask(detector: str, position: str) -> tuple[np.ndarray | None, dict]:
    """The mask drawn in DAWN for a detector and position (any nonzero value masked), or None if it is missing."""
    path = DRAWN_MASKS[(detector, position)]
    if not path.exists():
        warnings.warn(f"No drawn mask for {detector} at the {position} position ({path}); using the beamline mask "
                      "only. The drawn masks are not in data release 1.0.0 (import_dawn_masks.py).", stacklevel=2)
        return None, {"drawn_mask": None}
    with h5py.File(path, "r") as f:
        drawn = f["entry/mask/mask"][()] != 0
        source = json.loads(f["entry"].attrs.get("provenance", "{}"))
    if drawn.shape != SHAPES[detector]:
        raise ValueError(f"{path}: shape {drawn.shape}, expected {SHAPES[detector]}")
    return drawn, {"drawn_mask": str(path), "drawn_mask_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "drawn_mask_source": source}


def write_mask(path: Path, detector: str, position: str | None = None) -> tuple[Path, dict]:
    """The static mask: beamline .edf plus hot pixels from the dark scan, plus the drawn mask of ``position``."""
    beamline = read_edf_mask(EDF_MASKS[detector], SHAPES[detector])
    hot, info = hot_pixels(detector)
    mask = beamline | hot
    stats = info | {"beamline_mask": str(EDF_MASKS[detector]), "beamline_masked_fraction": float(beamline.mean()),
                    "added_hot_pixels_outside_beamline_mask": int((hot & ~beamline).sum())}
    if position is not None:
        drawn, drawn_info = read_drawn_mask(detector, position)
        stats |= drawn_info | {"position": position}
        if drawn is not None:
            stats["added_by_drawn_mask_fraction"] = float((drawn & ~mask).mean())
            mask = mask | drawn
    stats["masked_fraction"] = float(mask.mean())
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("entry/mask/mask", data=mask.astype(np.int8), compression="gzip")
        f["entry"].attrs["provenance"] = json.dumps(stats)
    return path, stats


# ----------------------------------------------------------------------------------------------------------------
# Monitors and transmissions
# ----------------------------------------------------------------------------------------------------------------


def read_monitors(m: Measurement) -> tuple[np.ndarray, np.ndarray]:
    """Dark-corrected i0 and i_t for the selected frames of a measurement, in frame order."""
    i0s, its = [], []
    for subdir, scan, sel in m.scans:
        with h5py.File(scan_path(subdir, scan, "_pcap"), "r") as f:
            d = f["entry/instrument/pandabox/data"]
            i0, it = d["i_0"][()], d["i_t"][()]
        idx = np.arange(i0.size) if sel is None else np.asarray(sel)
        i0s.append(i0[idx] - DARK_I0[m.period])
        its.append(it[idx] - DARK_IT)
    return np.concatenate(i0s), np.concatenate(its)


def frame_noise(values: np.ndarray, groups: list[int] | None = None) -> float:
    """Relative per-frame noise from successive differences, robust against slow drifts."""
    v = np.asarray(values, dtype=float)
    if v.size < 3:
        return float("nan")
    return float(np.std(np.diff(v), ddof=1) / np.sqrt(2) / np.mean(v))


def reference_ratio(label: str) -> dict[str, float]:
    """Mean dark-corrected i_t/i0 of an empty-beam measurement, with its standard error."""
    i0, it = read_monitors(MANIFEST.get(label) or MONITOR_REFERENCES[label])
    r = it / i0
    noise = frame_noise(r)
    return {"ratio": float(r.mean()), "relative_sem": float(noise / np.sqrt(r.size)), "frames": int(r.size),
            "relative_frame_noise": noise}


def mass_attenuation(material: dict[str, float]) -> tuple[float, float]:
    import xraylib

    total = sum(w * xraylib.CS_Total_CP(f, ENERGY_KEV) for f, w in material.items())
    photo = sum(w * xraylib.CS_Photo_CP(f, ENERGY_KEV) for f, w in material.items())
    return total, photo


def scattered_photon_factor(t_d: Any, material: dict[str, float] | None) -> tuple[np.ndarray, np.ndarray, float]:
    """c = T_d**-(1 - mu_photo/mu_total), per value: the absorption transmission is T_a = T_d * c (plan §5).

    Works element-wise, so each frame gets the factor of its own transmission and a result never depends on which
    other frames were processed with it. Returns (c, sigma_c with 30 % of c - 1, mu_photo/mu_total).
    """
    t = np.asarray(t_d, dtype=float)
    if material is None:
        return np.ones_like(t), np.zeros_like(t), float("nan")
    total, photo = mass_attenuation(material)
    ratio = photo / total
    c = np.where((t > 0) & (t < 1), t ** (-(1.0 - ratio)), 1.0)
    return c, 0.3 * (c - 1.0), float(ratio)


# ----------------------------------------------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------------------------------------------


def _frame_column(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1, 1, 1)


def _write(group: h5py.Group, name: str, data: Any, units: str | None = None, **attrs: Any) -> h5py.Dataset:
    ds = group.create_dataset(name, data=data)
    if units is not None:
        ds.attrs["units"] = units
    for k, v in attrs.items():
        ds.attrs[k] = v
    return ds


def preprocess_settings(label: str, variant: Variant, content_reference: str | None) -> dict[str, Any]:
    """Everything a preprocessed file depends on; its fingerprint names the file."""
    m = MANIFEST[label]
    ref_label = PERIOD_REFERENCE[m.period][0]
    refs = [MONITOR_REFERENCES.get(ref_label) or MANIFEST[ref_label]]
    if content_reference:
        refs.append(MANIFEST[content_reference])
    return {
        "version": PREPROCESS_VERSION, "measurement": asdict(m), "references": [asdict(r) for r in refs],
        "period_reference": PERIOD_REFERENCE[m.period], "step_event": STEP_EVENTS.get(m.period),
        "dark": [DARK_I0[r.period] for r in [m, *refs]] + [DARK_IT], "energy_keV": ENERGY_KEV,
        "scattered_photon_factor": variant.scattered_photon_factor, "sample_z_m": variant.sample_z(label),
        "background_scale": dict(variant.background_scale).get(label, 1.0), "content_reference": content_reference,
    }


def preprocess(label: str, out_dir: Path, *, variant: Variant = Variant(), content_reference: str | None = None,
               overwrite: bool = False) -> Path:
    """Write the compact MoDaCor-facing file for one measurement of the manifest.

    ``content_reference`` names the empty cell whose transmission is divided out to get T_content of a cell, from
    which the scattered-photon factor of the cell content follows. The file is named by the fingerprint of its
    settings and is reused only if that fingerprint matches.
    """
    m = MANIFEST[label]
    settings = preprocess_settings(label, variant, content_reference)
    out = Path(out_dir) / f"{label}_{fingerprint(settings)}.h5"
    if out.exists() and not overwrite:
        return out
    i0, it = read_monitors(m)
    ref_label, transfer = PERIOD_REFERENCE[m.period]
    ref = reference_ratio(ref_label)
    ratio = it / i0
    t_d = ratio / ref["ratio"]
    ratio_noise = frame_noise(ratio)
    i0_noise = frame_noise(i0)
    if not np.isfinite(ratio_noise):  # too few frames: use the period reference's pooled noise
        ratio_noise = i0_noise = ref["relative_frame_noise"]
    t_mean = float(t_d.mean())

    # Dark treatment as a recorded systematic: the transmission without the dark offsets, relative to the nominal.
    ref_m = MONITOR_REFERENCES.get(ref_label) or MANIFEST[ref_label]
    raw_i0, raw_it = i0 + DARK_I0[m.period], it + DARK_IT
    ref_i0, ref_it = read_monitors(ref_m)
    ref_raw = float(((ref_it + DARK_IT) / (ref_i0 + DARK_I0[ref_m.period])).mean())
    dark_effect = float(((raw_it / raw_i0) / ref_raw).mean() / t_mean - 1.0)

    use_c = variant.scattered_photon_factor
    content = None
    if m.role == "sample" and content_reference is not None:
        ec_i0, ec_it = read_monitors(MANIFEST[content_reference])
        t_content = ratio / float((ec_it / ec_i0).mean())  # per frame; the empty-beam factor cancels
        c, c_sigma, r = scattered_photon_factor(t_content, m.material if use_c else None)
        total, _ = mass_attenuation(m.material) if m.material else (float("nan"), 0)
        content = {"T_content_mean": float(t_content.mean()), "c_mean": float(c.mean()),
                   "c_range": [float(c.min()), float(c.max())], "mu_photo_over_total": r,
                   "mass_attenuation_total_cm2_g": total}
    elif m.role == "standard":
        c, c_sigma, r = scattered_photon_factor(t_d, m.material if use_c else None)
    else:
        c, c_sigma, r = scattered_photon_factor(t_d, None)
    t_a = t_d * c
    step = STEP_EVENTS.get(m.period)
    k = dict(variant.background_scale).get(label, 1.0)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    count_times = {}
    with h5py.File(tmp, "w") as target:
        for det, spec in DETECTORS.items():
            stacks, times, settings_pilatus = [], [], []
            for subdir, scan, sel in m.scans:
                with h5py.File(scan_path(subdir, scan, spec["file_suffix"]), "r") as f:
                    dset = f[spec["data"]]
                    idx = list(range(dset.shape[0])) if sel is None else list(sel)
                    stacks.append(dset[idx])
                    times.append(np.full(len(idx), float(f[spec["count_time"]][()])))
                    if det == "waxs":
                        g = f["entry/instrument/pilatus"]
                        settings_pilatus.append({"scan": scan, "energy": int(g["energy"][()]),
                                                 "threshold": int(g["threshold"][()])})
            data = np.concatenate(stacks)
            if data.shape[0] != i0.size:
                raise ValueError(f"{label}: {det} has {data.shape[0]} frames but the PandA {i0.size}.")
            if k == 0.0:  # diagnostic: no background; flagged pixels keep their flags
                data = np.where((data < 0) | (data >= 2**31), data, 0).astype(data.dtype)
            ds = target.create_dataset(f"entry/{det}/data", data=data, chunks=(1, *data.shape[1:]),
                                       **hdf5plugin.Bitshuffle())
            ds.attrs["units"] = "count"
            ds.attrs["copied_from"] = json.dumps([[s, sc, None if sel is None else list(sel)] for s, sc, sel in m.scans])
            if k == 0.0:
                ds.attrs["diagnostic"] = "counts set to zero (background omitted)"
            if settings_pilatus:
                ds.attrs["pilatus_settings"] = json.dumps(settings_pilatus)
            count_times[det] = np.concatenate(times)
        norm = target.create_group("modacor/normalization")
        for det, t in count_times.items():
            _write(norm, f"{det}_count_time", _frame_column(t), "s")
        i0_eff = i0 / k if k not in (0.0, 1.0) else i0  # diagnostic scaling: N -> k N
        _write(norm, "i0", _frame_column(i0_eff), "count/s", note=PROVISIONAL["monitor_units"])
        _write(norm, "i0_noise", _frame_column(np.abs(i0_eff) * i0_noise), "count/s")
        sample = target.create_group("entry/sample")
        _write(sample, "transmission", _frame_column(t_a), "dimensionless",
               definition="T_a = T_d * c; T_d = (i_t/i0)/(i_t/i0)_empty beam, dark-corrected")
        _write(sample, "transmission_diode", _frame_column(t_d), "dimensionless")
        _write(sample, "scattered_photon_factor", _frame_column(c), "dimensionless")
        _write(sample, "transmission_monitor_noise", _frame_column(t_a * ratio_noise), "dimensionless")
        _write(sample, "transmission_reference", _frame_column(t_a * ref["relative_sem"]), "dimensionless")
        _write(sample, "transmission_transfer", _frame_column(t_a * transfer), "dimensionless")
        _write(sample, "transmission_scattered_photons", _frame_column(t_d * c_sigma), "dimensionless")
        _write(sample, "transmission_step_event", _frame_column(t_a * (step[1] if step else 0.0)), "dimensionless",
               source=step[0] if step else "none")
        z = variant.sample_z(label)
        write_sample_plane(sample, z, m.sample_z_source if z == m.sample_z_m else f"diagnostic variant {variant.name}")
        if m.thickness_m is not None:
            _write(sample, "thickness", m.thickness_m, "m", source=m.thickness_source)
        prov = {
            "settings": settings,
            "fingerprint": fingerprint(settings),
            "period": m.period,
            "dark_offsets": {"i0": DARK_I0[m.period], "i_t": DARK_IT},
            "dark_treatment_effect_on_T": dark_effect,
            "transmission_reference": {"measurement": ref_label, **ref, "transfer_relative": transfer},
            "step_event": {"source": step[0], "relative": step[1]} if step else None,
            "T_d_mean": t_mean,
            "relative_frame_noise": {"ratio": ratio_noise, "i0": i0_noise},
            "scattered_photon_factor": {"applied": use_c, "c_mean": float(np.mean(c)),
                                        "c_range": [float(np.min(c)), float(np.max(c))], "mu_photo_over_total": r},
            "content": content,
            "background_scale": k,
            "provisional": PROVISIONAL,
        }
        target["entry"].attrs["provenance"] = json.dumps(prov, default=str)
    tmp.replace(out)
    return out


def read_provenance(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as f:
        return json.loads(f["entry"].attrs["provenance"])


@dataclass
class Prepared:
    work: Path
    variant: Variant = field(default_factory=Variant)
    measurements: dict[str, Path] = field(default_factory=dict)
    geometry: dict[str, Path] = field(default_factory=dict)
    frames: dict[str, dict[str, Any]] = field(default_factory=dict)
    masks: dict[str, Path] = field(default_factory=dict)
    mask_stats: dict[str, dict] = field(default_factory=dict)


RISSE_OFFSET_M = 0.013  # plan §4/§6: the Risse position is about 13 mm upstream of the coin-cell position
MASK_SETTINGS = {"dark_scan": DARK_SCAN, "frames": 200, "threshold_counts_per_frame": 0.05}


def prepare(work: Path = HERE / "work", *, variant: Variant = Variant(), overwrite: bool = False,
            labels: list[str] | None = None) -> Prepared:
    """Prepare geometry, masks and measurements for a variant. Every file is named by a fingerprint of its inputs."""
    work = Path(work)
    prep = Prepared(work, variant)
    for det in DETECTORS:
        poni = read_poni(PONI_FILES[det])
        for position in ("coin", "risse"):
            offset = variant.offset(det, position)
            frame = poni_to_frame(poni, offset)
            settings = {"poni": str(PONI_FILES[det]), "position": position, "sample_z_offset_m": offset,
                        "frame": frame, "version": PREPROCESS_VERSION}
            path = work / "calibration" / f"geometry_{det}_{position}_{fingerprint(settings)}.h5"
            if overwrite or not path.exists():
                write_geometry(path, frame, settings | {"note": PROVISIONAL["geometry"],
                                                         "basis": PROVISIONAL["detector_basis"]})
            prep.geometry[f"{det}_{position}"] = path
            prep.frames[f"{det}_{position}"] = frame
        # masks[det]: beamline .edf + hot pixels (the calibrant ring checks); masks[f"{det}_{position}"]: plus the
        # mask drawn for that position (the pipeline).
        for position in (None, "coin", "risse"):
            settings = MASK_SETTINGS | {"det": det, "edf": str(EDF_MASKS[det])}
            name = det
            if position is not None:
                drawn = DRAWN_MASKS[(det, position)]
                settings |= {"position": position, "drawn": str(drawn), "version": PREPROCESS_VERSION,
                             "drawn_sha256": hashlib.sha256(drawn.read_bytes()).hexdigest() if drawn.exists() else None}
                name = f"{det}_{position}"
            mask_path = work / "calibration" / f"mask_{name}_{fingerprint(settings)}.h5"
            if overwrite or not mask_path.exists():
                prep.masks[name], prep.mask_stats[name] = write_mask(mask_path, det, position)
            else:
                prep.masks[name] = mask_path
                prep.mask_stats[name] = read_provenance(mask_path)
    for label in labels or list(MANIFEST):
        prep.measurements[label] = preprocess(
            label, work / "preprocessed", variant=variant, overwrite=overwrite,
            content_reference="empty_cell" if MANIFEST[label].role == "sample" else None)
    return prep


# ----------------------------------------------------------------------------------------------------------------
# Systematic budget (plan §5), kept apart from the Stage 0 uncertainties the pipeline propagates
# ----------------------------------------------------------------------------------------------------------------


def systematic_budget(prep: Prepared, scale_fit_relative: float | None = None,
                      gcl_over_srm: float | None = None, calibrant: str = "srm") -> list[dict[str, Any]]:
    """The per-segment source table of plan §5 for the prepared measurements.

    Each row names a source, what it acts on, its relative size (or ``None`` if not yet known), signed scenarios
    where the plan gives them, and whether the Stage 0 pipeline already carries it as an uncertainty key. The rows
    are not combined into one number: several share elementary sources and some are still open.
    """
    prov = {label: read_provenance(path) for label, path in prep.measurements.items()}
    srm, gcl = prov.get("srm3600"), prov.get("gcl")
    rows: list[dict[str, Any]] = [
        {"source": "srm3600_certified_curve", "acts_on": "absolute scale, all segments", "relative": 0.0231,
         "status": "certificate", "in_stage0": False},
        {"source": "srm3600_thickness", "acts_on": "absolute scale, all segments", "relative": 0.0114,
         "status": "certificate", "in_stage0": False},
        {"source": f"{calibrant}_scale_fit", "acts_on": "absolute scale, all segments", "relative": scale_fit_relative,
         "status": "fit (Stage 0)", "in_stage0": True},
        {"source": "p1_to_p2a_transfer", "acts_on": "T of P2a/P2b measurements (SRM 3600), so the absolute scale",
         "relative": PERIOD_REFERENCE["P2a"][1], "status": "provisional (plan §5)",
         "in_stage0": "on the SRM lane only; not propagated into the scale factor's uncertainty"},
        {"source": "cell5_event", "acts_on": "T and N of P2b frames (relative to the P1 reference and the SRM scale)",
         "relative": CELL5_STEP, "status": "assigned (maintainer's rule, plan §5)",
         "signed_scenarios": {"sample_changed": {"T_P2b": 0.0, "N_P2b": 0.0, "P3_on_SRM_scale": 0.0},
                              "diode_response_fell": {"T_P2b": -CELL5_STEP, "N_P2b": CELL5_STEP, "P3_on_SRM_scale": 0.0},
                              "fewer_photons_per_i0": {"T_P2b": -CELL5_STEP, "N_P2b": 0.0,
                                                       "P3_on_SRM_scale": -CELL5_STEP}},
         "in_stage0": "as 'transmission_step_event' on P2b measurements only (none in this run)"},
        {"source": "g_change_P2a_to_P3", "acts_on": "P3 intensities on the SRM 3600 scale (Cell 6, GC L)",
         "relative": None, "status": "unknown; the GC L / SRM 3600 comparison measures its sum with the geometry and "
         "the transfer", "observed_gcl_over_srm_minus_1": None if gcl_over_srm is None else gcl_over_srm - 1,
         "in_stage0": False},
        {"source": "dark_treatment", "acts_on": "T per measurement (raw minus dark-corrected, relative)",
         "relative": {label: p["dark_treatment_effect_on_T"] for label, p in prov.items()},
         "status": "recorded systematic (plan §5)", "in_stage0": False},
        {"source": "scattered_photon_factor", "acts_on": "T_a of standards and cell content",
         "relative": {label: p["scattered_photon_factor"]["c_mean"] - 1 for label, p in prov.items()},
         "status": "provisional model; 30 % of c - 1 carried", "in_stage0": True},
        {"source": "detector_distances", "acts_on": "q scale and solid angle, per detector and sample position",
         "relative": None, "status": "ring-calibrated (22 Dec), silver behenate d-spacings measured on WAXS; the "
         "residual rests on those d-spacings and on the beamline's answer about the day-one specimen",
         "in_stage0": False},
        {"source": "gcl_scale_uncertainty",
         "acts_on": "absolute scale, all segments" if calibrant == "gcl" else "the GC L check only", "relative": None,
         "status": "estimated, not certified; still to be given (plan §8 item 20)", "in_stage0": False},
        {"source": "waxs_self_absorption", "acts_on": "WAXS intensities at high angle (cells)", "relative": None,
         "status": "bound outstanding (plan §5)", "in_stage0": False},
        {"source": "pilatus_sensor_and_polarisation", "acts_on": "WAXS scale and angular shape", "relative": None,
         "status": "Pilatus 450 µm Si and f = 0.99 unconfirmed (plan §8 item 21)", "in_stage0": False},
    ]
    if calibrant == "gcl":
        for row in rows[:2]:
            row["acts_on"] = "the SRM 3600 check only (comparison pipeline)"
    if srm and gcl:
        rows[0]["segments"] = {"srm3600": srm["period"], "gcl": gcl["period"]}
    return rows
