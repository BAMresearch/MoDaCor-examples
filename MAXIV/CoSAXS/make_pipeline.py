"""Write the CoSAXS M2 prototype pipeline YAMLs.

MoDaCor step blocks substitute whole values only, so every lane needs its source paths spelled out. This script
builds those lane parameters from a few names and writes two pipelines; edit this script, not the YAML:

- ``pipelines/CoSAXS_SAXS_WAXS_risse_operando.yaml``, the production pipeline: one intensity calibration
  (``CALIBRANT``), applied to SAXS and WAXS;
- ``pipelines/CoSAXS_calibration_comparison.yaml``, the diagnostic pipeline: both glassy carbons fitted, the first
  one's scale applied, the other put on that scale as a check (the diagnostics and the shape studies use it).

The structure follows ``DLS/I22/pipelines/I22_SAXS_WAXS_solids_operando.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import yaml

import cosaxs_helpers as ch

HERE = Path(__file__).resolve().parent
OUT = HERE / "pipelines" / "CoSAXS_SAXS_WAXS_risse_operando.yaml"
COMPARISON_OUT = HERE / "pipelines" / "CoSAXS_calibration_comparison.yaml"

# The production calibrant: "srm" (NIST SRM 3600: certified curve and thickness; plan revision 4) or "gcl" (GC L:
# fits its reference flat, but its thickness and the uncertainty of its scale are not yet known). The maintainer
# decides which one can safely be used (outstanding issue 5); the other then stays in the comparison pipeline only.
CALIBRANT = "srm"
LABEL = {"srm": "SRM 3600", "gcl": "GC L"}
POSITION = {"srm": "coin-cell position, period P2a", "gcl": "Risse position, period P3"}


def description(calibrants: tuple[str, ...]) -> str:
    primary = calibrants[0]
    if len(calibrants) == 1:
        cal = (f"The absolute scale is fitted on {LABEL[primary]} ({POSITION[primary]}) and applied to SAXS and WAXS; "
               f"this is the production pipeline with one calibration (the comparison of both standards is a separate "
               f"pipeline). ")
    else:
        other = calibrants[1]
        cal = (f"Comparison pipeline: the absolute scale is fitted on {LABEL[primary]} ({POSITION[primary]}) and "
               f"applied to SAXS and WAXS; {LABEL[other]} ({POSITION[other]}) is fitted as well and put on the "
               f"{LABEL[primary]} scale as a check. ")
    return (
        "M2 prototype for the MAX IV CoSAXS operando beamtime (proposal 20260898), adapted from the DLS I22 combined "
        "SAXS/WAXS pipeline. One sample frame per run; the runner reruns only the sample lanes for later frames, and "
        "the references are reduced over their frame axis. Every measurement is divided by its count time, its "
        "absorption transmission T_a = c T_d (provisional scattered-photon factor c) and its dark-corrected i0; then "
        "the background is subtracted: the dry empty Risse cell for the cell, the day-two (P3) empty beam for the "
        "glassy carbons. The detector frames are converted from the beamline .poni files in preprocessing, with each "
        "detector's distance at each sample position taken from its own calibrant rings (silver behenate d-spacings "
        "measured on WAXS), because the day-one silver behenate behind the SAXS .poni reads 1.9 % large. The lab origin of each "
        "position is its calibrant plane; each geometry lane reads the sample plane of the measurement it serves from "
        "that measurement's NeXus transformation /entry/sample/transformations/sample_z, so a cell whose electrode sits "
        "off the calibrant plane gets its own q, solid angle and polarisation maps, the same plane for SAXS and WAXS. "
        "Each geometry lane also loads the mask of its detector and position: the beamline .edf mask, hot pixels from "
        "the dark scan and a mask drawn by hand for that position, because the shadows depend on where the sample sits. " + cal +
        "The cell result is a scattering probability per solid angle, (dSigma/dOmega) d, in 1/sr, because the "
        "thickness of the cell content is not yet measured (plan milestone M3). Provisional settings are listed in the "
        "plan, section 5, and in cosaxs_helpers.py."
    )


# lane: (processing key, source reference, detector)
NORMALIZE_LANES = {
    "saxs_sample": ("sample", "sample", "saxs"),
    "waxs_sample": ("waxs_sample", "sample", "waxs"),
    "saxs_background": ("background", "empty_cell", "saxs"),
    "waxs_background": ("waxs_background", "empty_cell", "waxs"),
    "saxs_gcl": ("gcl", "gcl", "saxs"),
    "saxs_gcl_background": ("gcl_background", "empty_beam_p3", "saxs"),
    "saxs_srm": ("srm", "srm3600", "saxs"),
    # The source reference "srm_background" is the P3 empty beam by default (maintainer, 22 Dec: the P1 frame
    # over-subtracts at low q); the runner maps it to a measurement (Variant.srm_background).
    "saxs_srm_background": ("srm_background", "srm_background", "saxs"),
}
BASE_NORMALIZE = ("saxs_sample", "waxs_sample", "saxs_background", "waxs_background")
BASE_CORRECT = ("saxs", "waxs")
# The lanes each calibrant adds: normalize lanes, its correct lane, its geometry lane.
CALIBRANT_LANES = {"srm": (("saxs_srm", "saxs_srm_background"), "saxs_srm", "srm_saxs"),
                   "gcl": (("saxs_gcl", "saxs_gcl_background"), "saxs_gcl", "gcl_saxs")}
# Geometry lanes, one per measurement and detector, because each measurement has its own sample plane:
# lane: (processing key, detector, detector frame source, measurement source whose sample plane it uses, bin min,
# bin max, spacing, number of bins). The SAXS and WAXS lanes of the cell read the same sample plane.
GEOMETRY_LANES = {
    "cell_saxs": ("saxs_static", "saxs", "geometry_saxs_risse", "sample", 0.05, 4.5, "log", 300),
    "cell_waxs": ("waxs_static", "waxs", "geometry_waxs_risse", "sample", 1.6, 32.0, "linear", 1200),
    "gcl_saxs": ("gcl_saxs_static", "saxs", "geometry_saxs_risse", "gcl", 0.05, 4.5, "log", 300),
    "srm_saxs": ("saxs_coin_static", "saxs", "geometry_saxs_coin", "srm3600", 0.05, 4.5, "log", 300),
}
SAMPLE_PLANE_PATH = "/entry/sample/transformations/sample_z"
# lane: (normalize lane of the measurement, normalize lane of its background, geometry lane, sensor thickness in mm)
CORRECT_LANES = {
    "saxs": ("saxs_sample", "saxs_background", "cell_saxs", 0.45),
    # Provisional: the Pilatus sensor thickness is not confirmed (plan section 8, item 21).
    "waxs": ("waxs_sample", "waxs_background", "cell_waxs", 0.45),
    "saxs_gcl": ("saxs_gcl", "saxs_gcl_background", "gcl_saxs", 0.45),
    "saxs_srm": ("saxs_srm", "saxs_srm_background", "srm_saxs", 0.45),
}
CALIBRATIONS = {
    # standard: (processing key, source, reference source, reference intensity units, fit range in 1/nm)
    # From 0.2 nm^-1, as in the first prototype; with the P3 background the SRM 3600 holds to 0.08 nm^-1, and a
    # lower start (issue 2 of the outstanding issues) moves GC L / SRM 3600 by about 0.5 %.
    "srm": ("srm", "srm3600", "srm3600_reference", "1/(m*sr)", (0.2, 2.0)),
    "gcl": ("gcl", "gcl", "gcl_reference", "1/(cm*sr)", (0.12, 2.0)),
}


def lanes(calibrants: tuple[str, ...]) -> tuple[list[str], list[str], list[str]]:
    """The normalize, geometry and correct lanes a pipeline with these calibrants needs."""
    normalize, correct, geometry = list(BASE_NORMALIZE), list(BASE_CORRECT), ["cell_saxs", "cell_waxs"]
    for cal in calibrants:
        norm, corr, geo = CALIBRANT_LANES[cal]
        normalize += norm
        correct.append(corr)
        if geo not in geometry:
            geometry.append(geo)
    return normalize, geometry, correct


def normalize_block(calibrants: tuple[str, ...] = ("srm", "gcl")) -> dict:
    items = {}
    for lane in lanes(calibrants)[0]:
        key, src, det = NORMALIZE_LANES[lane]
        items[lane] = {
            "processing_key": key,
            "signal_location": f"{src}::/entry/{det}/data",
            "count_time_source": f"{src}::/modacor/normalization/{det}_count_time",
            "count_time_units_source": f"{src}::/modacor/normalization/{det}_count_time@units",
            "transmission_source": f"{src}::/entry/sample/transmission",
            "transmission_units_source": f"{src}::/entry/sample/transmission@units",
            "transmission_uncertainties": {
                name: f"{src}::/entry/sample/{name}"
                for name in ("transmission_monitor_noise", "transmission_reference", "transmission_transfer",
                             "transmission_scattered_photons", "transmission_step_event")
            },
            "i0_source": f"{src}::/modacor/normalization/i0",
            "i0_units_source": f"{src}::/modacor/normalization/i0@units",
            "i0_noise_source": f"{src}::/modacor/normalization/i0_noise",
        }
    key = ["${processing_key}"]
    steps = {
        "load": {"module": "AppendProcessingData", "short_title": "Load detector frames", "configuration": {
            "processing_key": "${processing_key}", "databundle_output_key": "signal",
            "signal_location": "${signal_location}", "units_override": "count", "rank_of_data": 2}},
        "raw_mask": {"module": "ThresholdMask", "short_title": "Raw-count validity mask", "requires_steps": [".load"],
                     "configuration": {"with_processing_keys": key, "source_basedata_key": "signal",
                                       "target_mask_key": "raw_count_mask", "lower_bound": 0.0,
                                       "upper_bound": 10000000.0, "mask_mode": "outside"}},
        "poisson": {"module": "PoissonUncertainties", "short_title": "Poisson uncertainties",
                    "requires_steps": [".raw_mask"], "configuration": {"with_processing_keys": key}},
        "normalize_time": {"module": "Divide", "short_title": "Count-time normalization",
                           "requires_steps": [".poisson"], "configuration": {
                               "divisor_source": "${count_time_source}",
                               "divisor_units_source": "${count_time_units_source}", "with_processing_keys": key}},
        "normalize_transmission": {"module": "Divide", "short_title": "Absorption-transmission normalization",
                                   "requires_steps": [".normalize_time"], "configuration": {
                                       "divisor_source": "${transmission_source}",
                                       "divisor_units_source": "${transmission_units_source}",
                                       "divisor_uncertainties_sources": "${transmission_uncertainties}",
                                       "with_processing_keys": key}},
        "normalize_flux": {"module": "Divide", "short_title": "Incident i0 normalization (dark-corrected)",
                           "requires_steps": [".normalize_transmission"], "configuration": {
                               "divisor_source": "${i0_source}", "divisor_units_source": "${i0_units_source}",
                               "divisor_uncertainties_sources": {"i0_noise": "${i0_noise_source}"},
                               "with_processing_keys": key}},
        "average_frames": {"module": "ReduceDimensionality", "short_title": "Average over the frame axis",
                           "requires_steps": [".normalize_flux"], "configuration": {
                               "axes": [0], "use_weights": True, "nan_policy": "propagate", "reduction": "mean",
                               "with_processing_keys": key}},
        "reduce_raw_mask": {"module": "ReduceMask", "short_title": "Collapse raw-count mask",
                            "requires_steps": [".average_frames"], "configuration": {
                                "with_processing_keys": key, "source_mask_key": "raw_count_mask",
                                "target_mask_key": "raw_count_mask", "axes": [0], "reduction": "any"}},
    }
    return {"for_each": items, "steps": steps}


def geometry_block(calibrants: tuple[str, ...] = ("srm", "gcl"), names: list[str] | None = None) -> dict:
    """The geometry lanes these calibrants need, or the lanes ``names`` (tests)."""
    items = {}
    for lane in names if names is not None else lanes(calibrants)[1]:
        key, det, geo, plane_source, bmin, bmax, spacing, nbins = GEOMETRY_LANES[lane]
        d = "/entry/instrument/detector"
        position = geo.rsplit("_", 1)[1]  # the mask follows the position: its shadows depend on where the sample sits
        items[lane] = {
            "processing_key": key, "mask_location": f"mask_{det}_{position}::/entry/mask/mask",
            "det_z": f"{geo}::{d}/transformations/det_z", "det_z_units": f"{geo}::{d}/transformations/det_z@units",
            "det_x": f"{geo}::{d}/transformations/det_x", "det_x_units": f"{geo}::{d}/transformations/det_x@units",
            "det_y": f"{geo}::{d}/transformations/det_y", "det_y_units": f"{geo}::{d}/transformations/det_y@units",
            "pixel_fast": f"{geo}::{d}/x_pixel_size", "pixel_fast_units": f"{geo}::{d}/x_pixel_size@units",
            "pixel_slow": f"{geo}::{d}/y_pixel_size", "pixel_slow_units": f"{geo}::{d}/y_pixel_size@units",
            "sample_plane": {"type": "nexus", "source": plane_source, "transform_path": SAMPLE_PLANE_PATH},
            "wavelength": f"{geo}::/entry/sample/beam/incident_wavelength",
            "wavelength_units": f"{geo}::/entry/sample/beam/incident_wavelength@units",
            "bin_min": bmin, "bin_max": bmax, "spacing": spacing, "n_bins": nbins,
        }
    key = ["${processing_key}"]
    pitch = {"pixel_pitch_fast_source": "${pixel_fast}", "pixel_pitch_fast_units_source": "${pixel_fast_units}",
             "pixel_pitch_slow_source": "${pixel_slow}", "pixel_pitch_slow_units_source": "${pixel_slow_units}"}
    steps = {
        "load_shape": {"module": "AppendProcessingData", "short_title": "Load detector shape (from the mask)",
                       "configuration": {"processing_key": "${processing_key}", "databundle_output_key": "signal",
                                         "signal_location": "${mask_location}", "units_override": "count",
                                         "rank_of_data": 2}},
        "load_mask": {"module": "AppendProcessingData",
                      "short_title": "Load static mask (beamline .edf + dark hot pixels + mask drawn for the position)",
                      "configuration": {"processing_key": "${processing_key}", "databundle_output_key": "mask",
                                        "signal_location": "${mask_location}", "units_override": "dimensionless",
                                        "rank_of_data": 2}},
        # The static mask does not change from frame to frame, so it is dilated once here, not in every frame's
        # correction lane; the raw-count masks of each frame are added to it undilated (combine_masks).
        "dilate_mask": {"module": "DilateMask", "short_title": "Dilate the static mask",
                        "requires_steps": [".load_mask"], "configuration": {
                            "with_processing_keys": key, "source_mask_key": "mask", "target_mask_key": "mask",
                            "radius": 1, "footprint_shape": "square"}},
        "pixel_coordinates": {"module": "PixelCoordinates3D", "short_title": "Pixel coordinates (frame values from preprocessing)",
                              "requires_steps": [".load_shape"], "configuration": {
                                  "with_processing_keys": key,
                                  "det_coord_z_source": "${det_z}", "det_coord_z_units_source": "${det_z_units}",
                                  "det_coord_x_source": "${det_x}", "det_coord_x_units_source": "${det_x_units}",
                                  "det_coord_y_source": "${det_y}", "det_coord_y_units_source": "${det_y_units}",
                                  **pitch,
                                  # Provisional: fast axis horizontal (lab -x), slow axis vertical (lab -y).
                                  "basis_fast": [-1.0, 0.0, 0.0], "basis_slow": [0.0, -1.0, 0.0],
                                  "basis_normal": [0.0, 0.0, 1.0]}},
        "scattering_geometry": {"module": "XSGeometryFromPixelCoordinates", "short_title": "Scattering geometry",
                                "requires_steps": [".pixel_coordinates"], "configuration": {
                                    "with_processing_keys": key,
                                    # The measurement's NeXus sample translation (along the beam, from the
                                    # calibrant plane of its position).
                                    "sample_z_override": "${sample_plane}",
                                    "photon_source": "${wavelength}", "photon_units_source": "${wavelength_units}",
                                    **pitch, "detector_normal": [0.0, 0.0, 1.0]}},
        "index_pixels": {"module": "IndexByCoordinate", "short_title": "Index detector pixels by Q",
                         "requires_steps": [".scattering_geometry"], "configuration": {
                             "coordinate_key": "Q", "bin_min": "${bin_min}", "bin_max": "${bin_max}",
                             "bin_units": "1/nm", "spacing": "${spacing}", "n_bins": "${n_bins}",
                             "with_processing_keys": key}},
    }
    return {"for_each": items, "steps": steps}


def correct_block(calibrants: tuple[str, ...] = ("srm", "gcl")) -> dict:
    items = {}
    for lane in lanes(calibrants)[2]:
        meas, bg, geo_lane, sensor = CORRECT_LANES[lane]
        geo = GEOMETRY_LANES[geo_lane][2]
        items[lane] = {
            "processing_key": NORMALIZE_LANES[meas][0], "background_key": NORMALIZE_LANES[bg][0],
            "static_key": GEOMETRY_LANES[geo_lane][0],
            "normalized_requires": [f"normalize_frames.{meas}.reduce_raw_mask", f"normalize_frames.{bg}.reduce_raw_mask"],
            "map_requires": [f"correct_detector.{lane}.subtract_background",
                             f"detector_geometry.{geo_lane}.index_pixels", f"detector_geometry.{geo_lane}.dilate_mask"],
            "wavelength_source": f"{geo}::/entry/sample/beam/incident_wavelength",
            "wavelength_units_source": f"{geo}::/entry/sample/beam/incident_wavelength@units",
            "sensor_thickness": sensor,
        }
    key = ["${processing_key}"]
    steps = {
        "subtract_background": {"module": "SubtractDatabundles", "short_title": "Subtract the normalized background",
                                "requires_steps": "${normalized_requires}", "configuration": {
                                    "with_processing_keys": ["${processing_key}", "${background_key}"]}},
        "attach_maps": {"module": "CopyDataBundleKeys", "short_title": "Attach detector maps",
                        "requires_steps": "${map_requires}", "configuration": {
                            "with_processing_keys": ["${processing_key}", "${static_key}"],
                            "data_keys": ["Q", "Psi", "TwoTheta", "CosAlpha", "Omega", "bin_index"],
                            "copy": False}},
        # The static mask is attached as a copy: combine_masks ORs each frame's raw-count masks into it in place,
        # which must not reach the geometry lane's mask (later frames and lanes reuse it).
        "attach_mask": {"module": "CopyDataBundleKeys", "short_title": "Attach a copy of the dilated static mask",
                        "requires_steps": "${map_requires}", "configuration": {
                            "with_processing_keys": ["${processing_key}", "${static_key}"],
                            "data_keys": ["mask"], "copy": True}},
        "attach_background_mask": {"module": "CopyDataBundleKeys", "short_title": "Attach background raw mask",
                                   "requires_steps": [".subtract_background"], "configuration": {
                                       "with_processing_keys": ["${processing_key}", "${background_key}"],
                                       "key_map": {"raw_count_mask": "background_raw_count_mask"}, "copy": False}},
        "combine_masks": {"module": "BitwiseOrMasks", "short_title": "Combine masks",
                          "requires_steps": [".attach_maps", ".attach_mask", ".attach_background_mask"], "configuration": {
                              "with_processing_keys": key, "target_mask_key": "mask",
                              "source_mask_keys": ["raw_count_mask", "background_raw_count_mask"]}},
        "solid_angle": {"module": "SolidAngleCorrection", "short_title": "Solid-angle correction",
                        "requires_steps": [".combine_masks"], "configuration": {"with_processing_keys": key}},
        "detector_efficiency": {"module": "DetectorEfficiencyCorrection",
                                "short_title": "Absolute silicon-sensor efficiency",
                                "requires_steps": [".solid_angle"], "configuration": {
                                    "with_processing_keys": key, "chemical_formula": "Si", "density": 2.33,
                                    "density_units": "g/cm^3", "thickness": "${sensor_thickness}",
                                    "thickness_units": "mm", "wavelength_source": "${wavelength_source}",
                                    "wavelength_units_source": "${wavelength_units_source}",
                                    # Absolute efficiency: one scale factor is shared by both detectors (plan §5).
                                    "normalize_to_normal_incidence": False}},
        "polarization": {"module": "PolarizationCorrection",
                         "short_title": "Polarization correction (provisional fraction)",
                         "requires_steps": [".detector_efficiency"], "configuration": {
                             "with_processing_keys": key, "mode": "linear_fraction",
                             # Provisional: undulator source, horizontal polarisation; to be confirmed.
                             "polarization_factor": 0.99, "polarization_angular_offset": 0.0,
                             "polarization_angular_offset_units": "degree"}},
        "azimuthal_average": {"module": "IndexedAverager", "short_title": "Azimuthal integration",
                              "requires_steps": [".polarization"], "configuration": {
                                  "value_key": "signal", "index_key": "bin_index", "axis_key": "Q",
                                  "mask_key": "mask", "use_value_weights": True,
                                  "use_value_uncertainty_weights": False, "uncertainty_weight_key": None,
                                  "with_processing_keys": key}},
        "combine_uncertainties": {"module": "CombineUncertaintiesMax", "short_title": "Combine Poisson and SEM",
                                  "requires_steps": [".azimuthal_average"], "configuration": {
                                      "with_processing_keys": key, "target_basedata_key": "signal",
                                      "combinations": {"combined": ["Poisson", "SEM"]}, "ignore_missing": True}},
    }
    return {"for_each": items, "steps": steps}


def calibrate_block(calibrants: tuple[str, ...] = ("srm", "gcl")) -> dict:
    items = {}
    for std in calibrants:
        key, src, ref, ref_units, (fmin, fmax) = CALIBRATIONS[std]
        items[std] = {
            "processing_key": key, "fit_key": f"{key}_fit", "reference_key": ref,
            "reference_intensity": f"{ref}::I", "reference_sigma": f"{ref}::I_sigma", "reference_q": f"{ref}::Q",
            "reference_units": ref_units,
            "thickness_source": f"{src}::/entry/sample/thickness",
            "thickness_units_source": f"{src}::/entry/sample/thickness@units",
            "integrated": [f"correct_detector.saxs_{std}.combine_uncertainties"],
            "fit_min": fmin, "fit_max": fmax, "diagnostic_prefix": f"{key}_fit",
        }
    steps = {
        "reference_intensity": {"module": "AppendProcessingData", "short_title": "Load the reference intensity",
                                "configuration": {"processing_key": "${reference_key}",
                                                  "databundle_output_key": "signal",
                                                  "signal_location": "${reference_intensity}",
                                                  "units_override": "${reference_units}",
                                                  "uncertainties_sources": {"combined": "${reference_sigma}"},
                                                  "rank_of_data": 1}},
        "reference_q": {"module": "AppendProcessingData", "short_title": "Load the reference Q",
                        "requires_steps": [".reference_intensity"], "configuration": {
                            "processing_key": "${reference_key}", "databundle_output_key": "Q",
                            "signal_location": "${reference_q}", "units_override": "1/angstrom", "rank_of_data": 1}},
        "thickness": {"module": "Divide", "short_title": "Normalize by the standard's thickness",
                      "requires_steps": "${integrated}", "configuration": {
                          "divisor_source": "${thickness_source}", "divisor_units_source": "${thickness_units_source}",
                          "with_processing_keys": ["${processing_key}"]}},
        "copy_for_fit": {"module": "CopyDataBundleKeys", "short_title": "Copy the curve for the scale fit",
                         "requires_steps": [".thickness"], "configuration": {
                             "with_processing_keys": ["${fit_key}", "${processing_key}"],
                             "data_keys": ["signal", "Q"], "copy": True}},
        "scale_factor": {"module": "FindScaleFactor1D", "short_title": "Fit the absolute scale",
                         "requires_steps": [".copy_for_fit", ".reference_q"], "configuration": {
                             "with_processing_keys": ["${fit_key}", "${reference_key}"], "signal_key": "signal",
                             "independent_axis_key": "Q", "scale_output_key": "absolute_intensity_scale_factor",
                             "scale_uncertainty_key": "glassy_carbon_fit", "fit_background": False,
                             "fit_model": "lognormal", "uncertainty_weight_key": "combined",
                             "fit_min_val": "${fit_min}", "fit_max_val": "${fit_max}", "fit_val_units": "1/nm",
                             "require_overlap": True, "interpolation_kind": "linear", "robust_loss": "huber",
                             "robust_fscale": 1.0, "use_basedata_weights": True,
                             "diagnostic_prefix": "${diagnostic_prefix}"}},
    }
    return {"for_each": items, "steps": steps}


def scale_block(calibrants: tuple[str, ...] = ("srm", "gcl")) -> dict:
    primary = calibrants[0]
    fit = f"calibrate.{primary}.scale_factor"
    items = {
        "saxs": {"processing_key": "sample", "requires": [fit, "correct_detector.saxs.combine_uncertainties"]},
        "waxs": {"processing_key": "waxs_sample", "requires": [fit, "correct_detector.waxs.combine_uncertainties"]},
    }
    for other in calibrants[1:]:
        # The other standard on the primary's scale: the check against its own reference curve.
        items[f"{other}_check"] = {"processing_key": CALIBRATIONS[other][0],
                                   "requires": [fit, f"calibrate.{other}.copy_for_fit"]}
    steps = {"apply_scale": {"module": "MultiplyDatabundles", "short_title": f"Apply the {LABEL[primary]} scale",
                             "requires_steps": "${requires}", "configuration": {
                                 "with_processing_keys": ["${processing_key}", f"{CALIBRATIONS[primary][0]}_fit"],
                                 "multiplicand_data_key": "signal",
                                 "multiplier_data_key": "absolute_intensity_scale_factor"}}}
    return {"for_each": items, "steps": steps}


def pipeline(calibrants: tuple[str, ...] = (CALIBRANT,)) -> dict:
    """The pipeline with these calibrants; the first one's scale is applied to the sample."""
    one = len(calibrants) == 1
    return {
        "name": "CoSAXS combined SAXS/WAXS, Risse cells (M2 prototype, " + (
            f"{LABEL[calibrants[0]]} calibration)" if one else "calibration comparison)"),
        "description": description(calibrants),
        "step_blocks": {
            "normalize_frames": normalize_block(calibrants),
            "detector_geometry": geometry_block(calibrants),
            "correct_detector": correct_block(calibrants),
            "calibrate": calibrate_block(calibrants),
            "scale_sample": scale_block(calibrants),
        },
        "steps": {
            "CAT_IQ": {"module": "ConcatenateDatabundles", "short_title": "Combine SAXS and WAXS",
                       "requires_steps": ["scale_sample.saxs.apply_scale", "scale_sample.waxs.apply_scale"],
                       "configuration": {"with_processing_keys": ["sample", "waxs_sample"],
                                         "data_keys": ["signal", "Q"], "output_processing_key": "saxs_waxs_1d",
                                         "sort_by": "Q", "source_index_key": "detector_index",
                                         "uncertainty_key_policy": "require_matching"}},
        },
    }


def comparison_calibrants() -> tuple[str, ...]:
    return (CALIBRANT, *(c for c in CALIBRATIONS if c != CALIBRANT))


def main() -> None:
    ch.argument_parser(__doc__).parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by make_pipeline.py; edit that script, not this file.\n"
    for path, cals in ((OUT, (CALIBRANT,)), (COMPARISON_OUT, comparison_calibrants())):
        path.write_text(header + yaml.safe_dump(pipeline(cals), sort_keys=False, width=120), encoding="utf-8")
        print("written", path)


if __name__ == "__main__":
    main()
