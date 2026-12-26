"""Run the CoSAXS M2 prototype: prepare inputs, correct a few Cell 6 frames, write results, plots and diagrams.

Usage (from the MoDaCor development environment, Python 3.12+ with hdf5plugin and xraylib):

    python run_prototype.py [--frames N] [--comparison] [--overwrite] [--full-output]

The production pipeline has one intensity calibration (``make_pipeline.CALIBRANT``); ``--comparison`` runs the
pipeline that fits both glassy carbons and puts the second on the first one's scale (results in
``work/output_comparison/``).

Frame 0 runs the whole pipeline. Later frames rerun only the sample lanes against the stored ProcessingData, so the
references (empty cell, empty beams, glassy carbons, geometry) are corrected once and every sample frame keeps its
identity. Results go to ``work/output/``: the 1D curves per frame (``cosaxs_m2_curves.h5`` and the MoDaCor
``/saxs_waxs_1d`` per frame in ``cosaxs_m2_prototype.h5``), the calibration fits, a geometry check against independent
formulas and the systematic budget of plan §5 (``summary.json``). Diagrams of the pipeline go to ``diagrams/``.
Diagnostic variants (``diagnostics.py``) call ``run`` with a ``cosaxs_helpers.Variant``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from copy import deepcopy
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import yaml

import cosaxs_helpers as ch
from modacor import ureg
from modacor.io.runtime_support import build_sources_from_specs, write_processing_data_hdf
from modacor.runner import run_pipeline_job
from modacor.runner.pipeline import Pipeline

HERE = Path(__file__).resolve().parent
PIPELINE = HERE / "pipelines" / "CoSAXS_SAXS_WAXS_risse_operando.yaml"
COMPARISON_PIPELINE = HERE / "pipelines" / "CoSAXS_calibration_comparison.yaml"
# Reference curves, not in the repository. GC L: the APS USAXS average the I22 example uses (tab-separated, 42 header
# lines, Q in 1/angstrom, I and sigma in 1/(cm sr)). SRM 3600: Table 1 of the NIST certificate (tab-separated, no
# header, Q in 1/angstrom, I in 1/(m sr), i.e. the certified values x 100, and a sigma column; the prototype's file
# carries a flat 5 %).
GC_L_REFERENCE = Path(os.environ.get("COSAXS_GCL_REFERENCE", HERE / "data" / "Glassy Carbon L average.dat"))
SRM_REFERENCE = Path(os.environ.get("COSAXS_SRM3600_REFERENCE", HERE / "data" / "SRM3600_table1.dat"))
SAMPLE_STEP_PREFIXES = (
    "normalize_frames.saxs_sample.", "normalize_frames.waxs_sample.", "correct_detector.saxs.",
    "correct_detector.waxs.", "scale_sample.saxs.", "scale_sample.waxs.", "CAT_IQ",
)


def write_frame_file(sample_file: Path, index: int, out_dir: Path) -> Path:
    """One frame of a preprocessed measurement, with its monitors and transmissions, as its own file."""
    out = out_dir / f"{sample_file.stem}_frame{index:04d}.h5"
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(sample_file, "r") as src, h5py.File(out, "w") as dst:
        def copy(name: str, obj) -> None:
            if isinstance(obj, h5py.Dataset):
                data = obj[index:index + 1] if obj.ndim >= 1 and obj.shape[0] == src["entry/saxs/data"].shape[0] else obj[()]
                kwargs = {"chunks": (1, *obj.shape[1:]), **hdf5plugin.Bitshuffle()} if obj.ndim == 3 and obj.shape[1] > 1 else {}
                ds = dst.create_dataset(name, data=data, **kwargs)
                ds.attrs.update(dict(obj.attrs))
            else:
                dst.require_group(name).attrs.update(dict(obj.attrs))
        src.visititems(copy)
        dst["entry"].attrs.update(dict(src["entry"].attrs))
        dst["entry"].attrs["frame_index"] = index
    return out


def source_specs(prep: ch.Prepared, sample: Path) -> list[dict]:
    substitutions = dict(prep.variant.source_substitutions)
    specs = [{"ref": "sample", "type": "hdf", "location": str(sample)}]
    for label in ("empty_cell", "empty_beam_p3", "gcl", "srm3600"):
        specs.append({"ref": label, "type": "hdf", "location": str(prep.measurements[substitutions.get(label, label)])})
    specs.append({"ref": "srm_background", "type": "hdf", "location": str(prep.measurements[prep.variant.srm_background])})
    for name, path in prep.geometry.items():
        specs.append({"ref": f"geometry_{name}", "type": "hdf", "location": str(path)})
    for det, path in prep.masks.items():
        specs.append({"ref": f"mask_{det}", "type": "hdf", "location": str(path)})
    csv = {"delimiter": "\t", "names": ["Q", "I", "I_sigma"], "dtype": "float", "encoding": "utf-8"}
    specs.append({"ref": "gcl_reference", "type": "csv", "location": str(GC_L_REFERENCE),
                  "kwargs": {"iosource_method_kwargs": csv | {"skip_header": 42}}})
    specs.append({"ref": "srm3600_reference", "type": "csv", "location": str(SRM_REFERENCE),
                  "kwargs": {"iosource_method_kwargs": csv | {"skip_header": 0}}})
    return specs


def basedata(pd, key: str, name: str = "signal"):
    return pd[key][name]


def curve(pd, key: str) -> dict:
    sig, q = basedata(pd, key), basedata(pd, key, "Q")
    unc = {k: np.asarray(v, dtype=float) for k, v in sig.uncertainties.items()}
    q_nm = np.asarray(ureg.Quantity(np.asarray(q.signal, dtype=float), q.units).to("1/nm").magnitude)
    return {"q_1_per_nm": q_nm, "I": np.asarray(sig.signal, dtype=float), "units": str(sig.units),
            "uncertainties": unc}


def scale(pd, key: str) -> tuple[float, dict]:
    sf = basedata(pd, key, "absolute_intensity_scale_factor")
    unc = {k: float(np.ravel(v)[0]) for k, v in sf.uncertainties.items()}
    diag = {}
    for name in pd[key]:
        if name.startswith(key):
            v = pd[key][name]
            diag[name] = float(np.ravel(v.signal)[0])
    return float(np.ravel(sf.signal)[0]), unc | {"diagnostics": diag}


def render_diagrams(out_dir: Path, pipeline_file: Path = PIPELINE) -> dict[str, str]:
    """Grouped and flat diagrams of the expanded pipeline: Mermaid (Obsidian renders it), DOT and SVG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = Pipeline.from_yaml_file(pipeline_file)
    written = {}
    mermaid = pipeline.to_mermaid(direction="TB")
    (out_dir / "pipeline.mmd").write_text(mermaid, encoding="utf-8")
    written["mermaid"] = str(out_dir / "pipeline.mmd")
    for name, grouped in (("pipeline_grouped", True), ("pipeline_flat", False)):
        dot = pipeline.to_dot(direction="TB", group_step_blocks=grouped)
        (out_dir / f"{name}.dot").write_text(dot, encoding="utf-8")
        svg = out_dir / f"{name}.svg"
        subprocess.run(["dot", "-Tsvg", "-o", str(svg)], input=dot.encode(), check=True)
        written[name] = str(svg)
    (out_dir / "pipeline.drawio").write_text(pipeline.to_drawio(direction="TB"), encoding="utf-8")
    written["drawio"] = str(out_dir / "pipeline.drawio")
    return written


def calibrants_of(pipeline_file: Path) -> list[str]:
    """The calibrants of a pipeline YAML, the applied one first (its scale is what the sample lanes require)."""
    blocks = yaml.safe_load(pipeline_file.read_text())["step_blocks"]
    cals = list(blocks["calibrate"]["for_each"])
    applied = blocks["scale_sample"]["for_each"]["saxs"]["requires"][0].split(".")[1]
    return [applied, *(c for c in cals if c != applied)]


# Geometry processing key: (detector frame, measurement whose sample plane it uses); those present are checked.
GEOMETRY_CHECKS = {"saxs_static": ("saxs_risse", "cell6"), "waxs_static": ("waxs_risse", "cell6"),
                   "gcl_saxs_static": ("saxs_risse", "gcl"), "saxs_coin_static": ("saxs_coin", "srm3600")}


def check_geometry(pd, prep: ch.Prepared, polarisation_fraction: float = 0.99) -> dict[str, dict[str, float]]:
    """Compare MoDaCor's per-pixel maps with the independent untilted formulas (largest relative deviation)."""
    from modacor.models.scattering import linear_polarization_factor

    out = {}
    for key, (frame_name, label) in GEOMETRY_CHECKS.items():
        if key not in pd:
            continue
        bundle = pd[key]
        shape = np.asarray(bundle["Q"].signal).shape
        ref = ch.independent_geometry(ch.frame_at_sample(prep.frames[frame_name], prep.variant.sample_z(label)), shape)

        def values(name: str, units: str) -> np.ndarray:
            b = bundle[name]
            return np.asarray(ureg.Quantity(np.asarray(b.signal, dtype=float), b.units).to(units).magnitude)

        q, tth, psi, omega = values("Q", "1/nm"), values("TwoTheta", "radian"), values("Psi", "radian"), values("Omega", "sr")
        valid = ref["q"] > 1e-3 * ref["q"].max()
        pol = linear_polarization_factor(tth, psi, polarisation_fraction, 0.0)
        out[key] = {
            "sample_z_m": prep.variant.sample_z(label),
            "q_max_rel": float(np.max(np.abs(q[valid] / ref["q"][valid] - 1))),
            "two_theta_max_rel": float(np.max(np.abs(tth[valid] / ref["two_theta"][valid] - 1))),
            "cos2_psi_max_abs": float(np.max(np.abs(np.cos(psi[valid]) ** 2 - ref["cos2_psi"][valid]))),
            "omega_max_rel": float(np.max(np.abs(omega / ref["omega"] - 1))),
            "polarisation_max_rel": float(np.max(np.abs(np.asarray(pol) / ref["polarisation"](polarisation_fraction) - 1))),
        }
    return out


def write_curves(path: Path, group: str, curves: dict[str, dict]) -> None:
    """Compact export: q, I and every uncertainty key of each 1D curve."""
    with h5py.File(path, "a") as f:
        g = f.require_group(group)
        for name, c in curves.items():
            if name in g:
                del g[name]
            h = g.create_group(name)
            h.create_dataset("q", data=c["q_1_per_nm"]).attrs["units"] = "1/nm"
            h.create_dataset("I", data=c["I"]).attrs["units"] = c["units"]
            for key, v in c["uncertainties"].items():
                h.create_dataset(f"uncertainties/{key}", data=v).attrs["units"] = c["units"]


CALIBRATION_KEYS = {"srm": "srm", "gcl": "gcl"}  # calibrant: processing key of its curve (fit key: <key>_fit)


def default_out_dir(variant: ch.Variant, comparison: bool) -> Path:
    name = "output" if variant.name == "baseline" else f"output_{variant.name}"
    return HERE / "work" / (f"{name}_comparison" if comparison and variant.name == "baseline" else name)


def run(variant: ch.Variant = ch.Variant(), *, frames: int = 3, out_dir: Path | None = None, comparison: bool = False,
        full_output: bool = False, render: bool = True, overwrite: bool = False) -> dict:
    """Prepare inputs for a variant, correct ``frames`` Cell 6 frames and write the results to ``out_dir``.

    ``comparison`` runs the pipeline with both glassy carbons (the diagnostics use it); otherwise the production
    pipeline with one calibration.
    """
    pipeline_file = COMPARISON_PIPELINE if comparison else PIPELINE
    t0 = time.time()
    prep = ch.prepare(HERE / "work", variant=variant, overwrite=overwrite)
    print(f"[{variant.name}] prepared in {time.time() - t0:.1f} s")
    frame_dir = HERE / "work" / "frames"
    out_dir = out_dir or default_out_dir(variant, comparison)
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(prep.measurements["cell6"], "r") as f:
        n_avail = f["entry/saxs/data"].shape[0]
    n = min(frames, n_avail)

    pipeline = Pipeline.from_yaml_file(pipeline_file)
    sample_steps = {s.step_id for s in pipeline.static_order() if s.step_id.startswith(SAMPLE_STEP_PREFIXES)}

    results, pd, geometry_check = [], None, {}
    out_h5, curves_h5 = out_dir / "cosaxs_m2_prototype.h5", out_dir / "cosaxs_m2_curves.h5"
    for path in (out_h5, curves_h5):
        if path.exists():
            path.unlink()
    for k in range(n):
        frame_file = write_frame_file(prep.measurements["cell6"], k, frame_dir)
        sources = build_sources_from_specs(source_specs(prep, frame_file))
        t = time.time()
        if pd is None:
            result = run_pipeline_job(pipeline_file, sources=sources)
        else:
            result = run_pipeline_job(pipeline_file, sources=sources, processing_data=deepcopy(pd),
                                      selected_step_ids=sample_steps)
        pd = result.processing_data
        print(f"[{variant.name}] frame {k}: {len(result.executed_steps)} steps in {time.time() - t:.1f} s")
        # Per frame only the 1D result; the detector maps are the same for every frame.
        write_processing_data_hdf({"path": str(out_h5), "data_paths": ["/saxs_waxs_1d"]},
                                  run_name=f"cell6_frame{k:04d}", result=result)
        frame_curves = {"saxs": curve(pd, "sample"), "waxs": curve(pd, "waxs_sample")}
        write_curves(curves_h5, f"cell6_frame{k:04d}", frame_curves)
        results.append({"frame": k, **frame_curves})
        if k == 0:
            geometry_check = check_geometry(pd, prep)
            # The calibrants this pipeline fits, in its order: the first one's scale is applied.
            present = [c for c in ("srm", "gcl") if f"{CALIBRATION_KEYS[c]}_fit" in pd]
            ordered = [c for c in calibrants_of(pipeline_file) if c in present]
            paths = [f"/{CALIBRATION_KEYS[c]}_fit" for c in ordered]
            paths += ["/srm3600_reference" if c == "srm" else "/gcl_reference" for c in ordered]
            if full_output:  # detector maps and all intermediate keys, once
                paths += [f"/{CALIBRATION_KEYS[c]}" for c in ordered] + ["/sample", "/waxs_sample"]
            write_processing_data_hdf({"path": str(out_h5), "data_paths": paths}, run_name="calibration",
                                      result=result)
            calib = {"calibrants": ordered}
            for c in ordered:
                calib[c] = scale(pd, f"{CALIBRATION_KEYS[c]}_fit")
                calib[f"{c}_curve"] = curve(pd, CALIBRATION_KEYS[c])  # thickness-normalised, before any scale
            if len(ordered) == 2:  # the second standard was put on the first one's scale (the check lane)
                calib[f"{ordered[1]}_on_{ordered[0]}_scale"] = calib.pop(f"{ordered[1]}_curve")
            write_curves(curves_h5, "calibration", {k: v for k, v in calib.items() if isinstance(v, dict) and "I" in v})

    np.save(out_dir / "summary.npy", {"results": results, "calibration": calib}, allow_pickle=True)
    primary = calib["calibrants"][0]
    sf = calib[primary][0]
    fit_rel = float(np.sqrt(sum(v**2 for key, v in calib[primary][1].items() if key != "diagnostics")) / sf)
    ratio = calib["gcl"][0] / calib["srm"][0] if {"srm", "gcl"} <= set(calib["calibrants"]) else None
    summary = {
        "variant": {k2: v for k2, v in vars(variant).items()},
        "pipeline": str(pipeline_file),
        "frames": n,
        "calibrants": calib["calibrants"],
        **{f"{c}_scale_factor": calib[c] for c in calib["calibrants"]},
        "gcl_over_srm_scale": ratio,
        "geometry_check": geometry_check,
        "systematic_budget": ch.systematic_budget(prep, fit_rel, ratio, primary),
        "inputs": {"measurements": {k2: str(v) for k2, v in prep.measurements.items()},
                   "geometry": {k2: str(v) for k2, v in prep.geometry.items()},
                   "masks": {k2: str(v) for k2, v in prep.masks.items()}},
        "output": {"processing_data": str(out_h5), "curves": str(curves_h5)},
        "diagrams": (render_diagrams(HERE / "diagrams" / ("comparison" if comparison else ""), pipeline_file)
                     if render else {}),
        "provisional": ch.PROVISIONAL,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k2: v for k2, v in summary.items() if k2.endswith("_scale_factor") or k2 == "gcl_over_srm_scale"},
                     indent=1, default=str))
    return summary | {"_calibration": calib, "_results": results, "_prep": prep}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, default=3, help="number of Cell 6 frames to correct")
    parser.add_argument("--comparison", action="store_true",
                        help="run the comparison pipeline (both glassy carbons) instead of the production pipeline")
    parser.add_argument("--overwrite", action="store_true", help="redo the preparation")
    parser.add_argument("--full-output", action="store_true",
                        help="also write the detector maps and intermediate keys of frame 0 (about 2 GB)")
    args = parser.parse_args()
    run(ch.Variant(), frames=args.frames, comparison=args.comparison, full_output=args.full_output,
        overwrite=args.overwrite)


if __name__ == "__main__":
    main()
