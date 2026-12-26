"""Unit tests for the CoSAXS M2 prototype helpers, on synthetic inputs (no external drive needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cosaxs_helpers as ch  # noqa: E402
from run_prototype import write_frame_file  # noqa: E402

PONI = {
    "Detector_config": {"pixel1": 75e-6, "pixel2": 75e-6, "orientation": 3, "max_shape": [2162, 2068]},
    "Distance": 3.43, "Poni1": 0.0743214, "Poni2": 0.0119731, "Rot1": 0.0, "Rot2": 0.0, "Rot3": 0.0,
    "Wavelength": 6.888e-11,
}


def pixel_positions(frame: dict, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Lab-frame pixel centres as PixelCoordinates3D computes them from the frame."""
    origin = np.array([frame["det_x"], frame["det_y"], frame["det_z"]])
    e_fast, e_slow = np.array(frame["basis_fast"]), np.array(frame["basis_slow"])
    return (origin + ((rows + 0.5) * frame["pixel_slow"])[:, None] * e_slow
            + ((cols + 0.5) * frame["pixel_fast"])[:, None] * e_fast)


def test_poni_beam_centre_is_zero_based_pixel_centre():
    frame = ch.poni_to_frame(PONI)
    row, col = frame["beam_centre_px"]
    assert row == pytest.approx(0.0743214 / 75e-6 - 0.5)
    assert col == pytest.approx(0.0119731 / 75e-6 - 0.5)
    # The pixel at the beam centre sits on the beam axis (x = y = 0).
    pos = pixel_positions(frame, np.array([row]), np.array([col]))[0]
    assert pos[:2] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert pos[2] == pytest.approx(3.43)


def test_poni_frame_reproduces_pyfai_scattering_angle():
    frame = ch.poni_to_frame(PONI)
    rows, cols = np.array([0, 500, 2161, 990]), np.array([0, 1500, 2067, 159])
    pos = pixel_positions(frame, rows, cols)
    two_theta = np.arctan2(np.hypot(pos[:, 0], pos[:, 1]), pos[:, 2])
    # pyFAI, untilted: r = |((i + 0.5) p1 - poni1, (j + 0.5) p2 - poni2)|, tan(2 theta) = r / distance
    r = np.hypot((rows + 0.5) * 75e-6 - PONI["Poni1"], (cols + 0.5) * 75e-6 - PONI["Poni2"])
    assert two_theta == pytest.approx(np.arctan2(r, PONI["Distance"]), rel=1e-12)


def test_risse_offset_moves_the_detector_away():
    assert ch.poni_to_frame(PONI, 0.013)["det_z"] == pytest.approx(3.443)


def test_tilted_poni_is_refused():
    with pytest.raises(NotImplementedError):
        ch.poni_to_frame(PONI | {"Rot1": 0.01})


def test_edf_mask_roundtrip(tmp_path):
    mask = np.zeros((4, 6), dtype=np.uint8)
    mask[1, 2] = 1
    header = ("{\nEDF_DataBlockID = 0.Image.Psd ;\nDataType = UnsignedByte ;\nDim_1 = 6 ;\nDim_2 = 4 ;\n"
              "masked_value = nonzero ;\n")
    header = header.ljust(510) + "}\n"
    path = tmp_path / "mask.edf"
    path.write_bytes(header.encode("ascii") + mask.tobytes())
    out = ch.read_edf_mask(path, (4, 6))
    assert out.dtype == bool and out.sum() == 1 and out[1, 2]
    with pytest.raises(ValueError):
        ch.read_edf_mask(path, (5, 6))


def test_scattered_photon_factor():
    assert ch.scattered_photon_factor(0.9, None)[0] == 1.0
    assert ch.scattered_photon_factor(1.0, ch.CARBON)[0] == 1.0
    c, sigma, ratio = ch.scattered_photon_factor(0.935, ch.CARBON)
    assert 0.5 < ratio < 0.65  # photoabsorption is a bit over half of carbon's total attenuation at 18 keV
    assert c == pytest.approx(0.935 ** -(1 - ratio))
    assert c == pytest.approx(1.029, abs=0.002)
    assert sigma == pytest.approx(0.3 * (c - 1))


def test_frame_noise_ignores_slow_drift():
    rng = np.random.default_rng(1)
    drift = np.linspace(1.0, 1.1, 500)
    noisy = drift * (1 + 0.003 * rng.standard_normal(500))
    assert ch.frame_noise(noisy) == pytest.approx(0.003, rel=0.15)
    assert np.isnan(ch.frame_noise(np.array([1.0, 1.0])))


def test_write_frame_file_keeps_one_frame(tmp_path):
    src = tmp_path / "cell.h5"
    with h5py.File(src, "w") as f:
        f.create_dataset("entry/saxs/data", data=np.arange(3 * 4 * 5).reshape(3, 4, 5))
        f.create_dataset("entry/sample/transmission", data=np.array([0.9, 0.8, 0.7]).reshape(3, 1, 1))
        f.create_dataset("entry/sample/thickness", data=1e-3).attrs["units"] = "m"
        f["entry"].attrs["provenance"] = "{}"
    out = write_frame_file(src, 1, tmp_path / "frames")
    with h5py.File(out, "r") as f:
        assert f["entry/saxs/data"].shape == (1, 4, 5)
        assert f["entry/saxs/data"][0, 0, 0] == 20
        assert f["entry/sample/transmission"][()].ravel().tolist() == [0.8]
        assert f["entry/sample/thickness"][()] == 1e-3 and f["entry/sample/thickness"].attrs["units"] == "m"
        assert f["entry"].attrs["frame_index"] == 1


def test_sample_plane_is_a_nexus_translation_that_survives_the_frame_split(tmp_path):
    src = tmp_path / "cell.h5"
    with h5py.File(src, "w") as f:
        f.create_dataset("entry/saxs/data", data=np.zeros((2, 3, 4)))
        ch.write_sample_plane(f.create_group("entry/sample"), 0.0055, "test")
        f["entry"].attrs["provenance"] = "{}"
    with h5py.File(write_frame_file(src, 1, tmp_path / "frames"), "r") as f:
        ds = f["entry/sample/transformations/sample_z"]
        assert ds[()] == pytest.approx(0.0055)
        assert ds.attrs["transformation_type"] == "translation" and ds.attrs["units"] == "m"
        assert list(ds.attrs["vector"]) == [0.0, 0.0, 1.0] and ds.attrs["depends_on"] == "."
        assert f["entry/sample/depends_on"][()].decode() == "/entry/sample/transformations/sample_z"


def test_sample_plane_moves_the_detector_closer():
    frame = ch.poni_to_frame(PONI)
    assert ch.frame_at_sample(frame, 0.0055)["det_z"] == pytest.approx(3.43 - 0.0055)
    assert ch.Variant().sample_z("cell6") == ch.SAMPLE_Z_M["cell6"]
    assert ch.Variant("plane", sample_z_overrides_m=(("cell6", 0.0),)).sample_z("cell6") == 0.0
    assert ch.preprocess_settings("cell6", ch.Variant(), "empty_cell") != ch.preprocess_settings(
        "cell6", ch.Variant("plane", sample_z_overrides_m=(("cell6", 0.0),)), "empty_cell")


def test_cell_lanes_share_the_cell_sample_plane():
    import make_pipeline as mp

    lanes = mp.geometry_block(("srm", "gcl"))["for_each"]
    assert lanes["cell_saxs"]["sample_plane"] == lanes["cell_waxs"]["sample_plane"]
    assert lanes["cell_saxs"]["sample_plane"]["source"] == "sample"
    assert lanes["gcl_saxs"]["sample_plane"]["source"] == "gcl"
    assert lanes["srm_saxs"]["sample_plane"]["source"] == "srm3600"


def test_unsupported_detector_orientation_is_refused():
    with pytest.raises(NotImplementedError):
        ch.poni_to_frame(PONI | {"Detector_config": PONI["Detector_config"] | {"orientation": 2}})


def test_fingerprint_is_stable_and_sensitive():
    a = {"x": 1, "y": [1, 2]}
    assert ch.fingerprint(a) == ch.fingerprint({"y": [1, 2], "x": 1})
    assert ch.fingerprint(a) != ch.fingerprint(a | {"x": 2})
    base, no_c = ch.Variant(), ch.Variant("no_c", scattered_photon_factor=False)
    assert ch.preprocess_settings("gcl", base, None) != ch.preprocess_settings("gcl", no_c, None)
    # The variant's name alone does not create new files.
    assert ch.preprocess_settings("gcl", base, None) == ch.preprocess_settings("gcl", ch.Variant("renamed"), None)


def test_scattered_photon_factor_is_per_frame():
    t = np.array([0.93, 0.94, 0.95, 1.0])
    c, sigma, _ = ch.scattered_photon_factor(t, ch.CARBON)
    for k in range(t.size):  # a frame's factor does not depend on the other frames processed with it
        assert c[k] == pytest.approx(ch.scattered_photon_factor(t[k:k + 1], ch.CARBON)[0][0])
    assert c[-1] == 1.0 and sigma[-1] == 0.0


def test_independent_geometry_basics():
    frame = ch.poni_to_frame(PONI | {"Poni1": 990.5 * 75e-6, "Poni2": 159.5 * 75e-6})  # centre on pixel (990, 159)
    geo = ch.independent_geometry(frame, (2162, 2068))
    row, col = 990, 159
    assert frame["beam_centre_px"] == pytest.approx((row, col))
    assert geo["q"][row, col] == pytest.approx(0.0, abs=1e-9)
    assert geo["omega"][row, col] == pytest.approx(75e-6**2 / 3.43**2, rel=1e-9)
    assert geo["cos2_psi"][row, col + 100] == pytest.approx(1.0)  # along the fast axis: horizontal
    assert geo["cos2_psi"][row + 100, col] == pytest.approx(0.0, abs=1e-12)
    # Horizontal polarisation (f = 1) suppresses the horizontal direction, not the vertical one.
    assert geo["polarisation"](1.0)[row, col + 1800] < geo["polarisation"](1.0)[row + 1100, col]


def test_modacor_geometry_modules_match_independent_formulas(tmp_path, monkeypatch):
    """Module-level check: PixelCoordinates3D + XSGeometryFromPixelCoordinates against the textbook formulas."""
    yaml = pytest.importorskip("yaml")
    import make_pipeline as mp
    from modacor import ureg
    from modacor.io.runtime_support import build_sources_from_specs
    from modacor.models.scattering import linear_polarization_factor
    from modacor.runner import run_pipeline_job

    poni = {"Detector_config": {"pixel1": 1e-3, "pixel2": 1e-3, "orientation": 3, "max_shape": [40, 60]},
            "Distance": 0.05, "Poni1": 0.012, "Poni2": 0.0213, "Rot1": 0.0, "Rot2": 0.0, "Rot3": 0.0,
            "Wavelength": 1e-10}
    frame = ch.poni_to_frame(poni)
    ch.write_geometry(tmp_path / "geo.h5", frame, {})
    with h5py.File(tmp_path / "mask.h5", "w") as f:
        f.create_dataset("entry/mask/mask", data=np.zeros((40, 60), dtype=np.int8))
    sample_z = 0.004  # the measurement's sample plane, 4 mm downstream of the calibrant plane
    with h5py.File(tmp_path / "measurement.h5", "w") as f:
        ch.write_sample_plane(f.create_group("entry/sample"), sample_z, "test")
    monkeypatch.setattr(mp, "GEOMETRY_LANES",
                        {"t": ("t_static", "test", "geometry_t", "measurement", 0.1, 30.0, "log", 20)})
    pipeline_file = tmp_path / "geometry.yaml"
    pipeline_file.write_text(yaml.safe_dump({"name": "geometry test", "step_blocks": {"g": mp.geometry_block(names=["t"])}}))
    sources = build_sources_from_specs([{"ref": "geometry_t", "type": "hdf", "location": str(tmp_path / "geo.h5")},
                                        {"ref": "mask_test_t", "type": "hdf", "location": str(tmp_path / "mask.h5")},
                                        {"ref": "measurement", "type": "hdf",
                                         "location": str(tmp_path / "measurement.h5")}])
    bundle = run_pipeline_job(pipeline_file, sources=sources).processing_data["t_static"]

    def values(name: str, units: str) -> np.ndarray:
        b = bundle[name]
        return np.asarray(ureg.Quantity(np.asarray(b.signal, dtype=float), b.units).to(units).magnitude)

    ref = ch.independent_geometry(ch.frame_at_sample(frame, sample_z), (40, 60))
    assert values("Q", "1/nm") == pytest.approx(ref["q"], rel=1e-12, abs=1e-12)
    assert values("TwoTheta", "radian") == pytest.approx(ref["two_theta"], rel=1e-12, abs=1e-12)
    assert values("Omega", "sr") == pytest.approx(ref["omega"], rel=1e-12)
    psi = values("Psi", "radian")
    assert np.cos(psi) ** 2 == pytest.approx(ref["cos2_psi"], abs=1e-12)
    pol = linear_polarization_factor(values("TwoTheta", "radian"), psi, 0.99, 0.0)
    assert np.asarray(pol) == pytest.approx(ref["polarisation"](0.99), rel=1e-12)
    assert ref["two_theta"].max() > 0.5  # wide angles, so solid angle and polarisation are really tested


def test_default_distances_are_ring_calibrated():
    base = ch.Variant()
    for (det, pos), dist in ch.RING_DISTANCE_M.items():
        assert ch.PONI_DISTANCE_M[det] + base.offset(det, pos) == pytest.approx(dist, abs=1e-5)
    assert base.srm_background == "empty_beam_p3"


@pytest.mark.parametrize("calibrants", [("srm",), ("gcl",), ("srm", "gcl"), ("gcl", "srm")])
def test_pipeline_lanes_follow_the_calibrants(calibrants):
    import make_pipeline as mp

    pipe = mp.pipeline(calibrants)
    blocks = pipe["step_blocks"]
    assert list(blocks["calibrate"]["for_each"]) == list(calibrants)
    primary = calibrants[0]
    for lane in ("saxs", "waxs"):
        assert blocks["scale_sample"]["for_each"][lane]["requires"][0] == f"calibrate.{primary}.scale_factor"
    apply = blocks["scale_sample"]["steps"]["apply_scale"]["configuration"]["with_processing_keys"]
    assert apply[1] == f"{mp.CALIBRATIONS[primary][0]}_fit"
    checks = [k for k in blocks["scale_sample"]["for_each"] if k.endswith("_check")]
    assert checks == [f"{c}_check" for c in calibrants[1:]]
    # Only the lanes a calibrant needs: the coin-cell geometry belongs to the SRM 3600 alone.
    assert ("srm_saxs" in blocks["detector_geometry"]["for_each"]) == ("srm" in calibrants)
    assert ("gcl_saxs" in blocks["detector_geometry"]["for_each"]) == ("gcl" in calibrants)
    assert ("saxs_srm_background" in blocks["normalize_frames"]["for_each"]) == ("srm" in calibrants)
    assert ("saxs_gcl" in blocks["correct_detector"]["for_each"]) == ("gcl" in calibrants)


def test_written_pipelines_match_the_generator():
    yaml = pytest.importorskip("yaml")
    import make_pipeline as mp

    for path, cals in ((mp.OUT, (mp.CALIBRANT,)), (mp.COMPARISON_OUT, mp.comparison_calibrants())):
        assert yaml.safe_load(path.read_text()) == mp.pipeline(cals), f"rerun make_pipeline.py ({path.name})"


def _drawn_mask_setup(tmp_path, monkeypatch, values):
    shape = (3, 4)
    monkeypatch.setitem(ch.SHAPES, "waxs", shape)
    path = tmp_path / "waxs_risse_drawn_mask.h5"
    monkeypatch.setitem(ch.DRAWN_MASKS, ("waxs", "risse"), path)
    if values is not None:
        with h5py.File(path, "w") as f:
            f.create_dataset("entry/mask/mask", data=np.asarray(values, dtype=np.int8).reshape(shape))
    return shape


def test_drawn_mask_any_nonzero_value_is_masked(tmp_path, monkeypatch):
    _drawn_mask_setup(tmp_path, monkeypatch, [0, 1, 2, -1, 0, 0, 5, 0, 0, 0, 0, 127])
    drawn, info = ch.read_drawn_mask("waxs", "risse")
    assert drawn.tolist() == [[False, True, True, True], [False, False, True, False], [False, False, False, True]]
    assert info["drawn_mask_sha256"]


def test_missing_drawn_mask_warns_and_falls_back(tmp_path, monkeypatch):
    _drawn_mask_setup(tmp_path, monkeypatch, None)
    with pytest.warns(UserWarning, match="beamline mask only"):
        drawn, info = ch.read_drawn_mask("waxs", "risse")
    assert drawn is None and info == {"drawn_mask": None}


def test_position_mask_combines_beamline_hot_pixels_and_drawn_mask(tmp_path, monkeypatch):
    shape = _drawn_mask_setup(tmp_path, monkeypatch, [0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0])
    beamline = np.zeros(shape, bool)
    beamline[0, 0] = True
    hot = np.zeros(shape, bool)
    hot[1, 1] = True
    monkeypatch.setattr(ch, "read_edf_mask", lambda path, s: beamline)
    monkeypatch.setattr(ch, "hot_pixels", lambda det: (hot, {"hot_pixels": 1}))
    _, plain = ch.write_mask(tmp_path / "plain.h5", "waxs")
    path, stats = ch.write_mask(tmp_path / "risse.h5", "waxs", "risse")
    with h5py.File(path, "r") as f:
        mask = f["entry/mask/mask"][()] != 0
    assert mask.sum() == 4 and mask[0, 0] and mask[1, 1] and mask[2, 0] and mask[2, 1]
    assert plain["masked_fraction"] == pytest.approx(2 / 12)
    assert stats["added_by_drawn_mask_fraction"] == pytest.approx(2 / 12) and stats["position"] == "risse"


def test_geometry_lanes_load_the_mask_of_their_position():
    import make_pipeline as mp

    lanes = mp.geometry_block(names=list(mp.GEOMETRY_LANES))["for_each"]
    locations = {lane: params["mask_location"] for lane, params in lanes.items()}
    assert locations == {"cell_saxs": "mask_saxs_risse::/entry/mask/mask", "cell_waxs": "mask_waxs_risse::/entry/mask/mask",
                         "gcl_saxs": "mask_saxs_risse::/entry/mask/mask", "srm_saxs": "mask_saxs_coin::/entry/mask/mask"}
