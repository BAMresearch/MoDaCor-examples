"""Rerun the I22 combined pipeline and dump the glassy-carbon (GC L) calibration curves.

Cross-check for the CoSAXS flat excess (plan §8 item 30): the same GC L reference
curve, fitted with the same MoDaCor module, on I22 data. Runs the committed
I22 helpers (``git show HEAD:``, so uncommitted work in DLS/I22 is not used) in a
work folder that links to the I22 data and pipelines; nothing is written in DLS/I22.

    python run_gc.py baseline
    python run_gc.py bg_k0 work/i22_gcl_check/bgk/i22-977723_k0.nxs   # scaled background
    python analyse_gc.py baseline bg_k0 ...

The scaled backgrounds are copies of the preprocessed empty furnace with I0 divided
by k (see make_scaled_backgrounds).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import hdf5plugin  # noqa: F401
import numpy as np

import subprocess

SCRIPT_DIR = Path(__file__).resolve().parent
I22 = SCRIPT_DIR.parents[2] / "DLS" / "I22"
HERE = SCRIPT_DIR.parent / "work" / "i22_gcl_check"
sys.path.insert(0, str(SCRIPT_DIR.parent))
import cosaxs_helpers as ch  # noqa: E402
from modacor import ureg  # noqa: E402
from modacor.io import RuntimeBufferStore  # noqa: E402
from modacor.io.runtime_support import build_sinks_from_specs, build_sources_from_specs  # noqa: E402
from modacor.runner import run_pipeline_job  # noqa: E402


def work_folder():
    """Set up the work folder (links to the I22 data and pipelines) and import the committed I22 helpers."""
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / "proj").mkdir(exist_ok=True)
    for name in ("data", "pipelines"):
        if not (HERE / "proj" / name).is_symlink():
            (HERE / "proj" / name).symlink_to(I22 / name)
    (HERE / "i22_helpers.py").write_text(subprocess.run(
        ["git", "show", "HEAD:DLS/I22/i22_helpers.py"], cwd=I22, check=True, capture_output=True, text=True).stdout)
    sys.path.insert(0, str(HERE))
    import i22_helpers

    return i22_helpers


def q_per_nm(bd) -> np.ndarray:
    return (np.asarray(bd.signal) * ureg.Unit(str(bd.units))).to("1/nm").magnitude


def run(background_override: str | None, tag: str) -> dict:
    ih = work_folder()
    inputs = ih.prepare_inputs(HERE / "proj")
    regs = ih.source_registrations(inputs, sample=inputs.preprocessed_samples[0])
    if background_override is not None:
        regs = [r | {"location": background_override} if r["ref"] == "background" else r for r in regs]
    sink_h5 = HERE / f"sink_{tag}.h5"
    sink_h5.unlink(missing_ok=True)
    sinks = build_sinks_from_specs(
        [{"ref": "result_hdf", "type": "hdf", "location": str(sink_h5)},
         {"ref": "plots", "type": "plotly_json", "location": "buffer://session"}],
        buffer_store=RuntimeBufferStore(), session_id="gc-check")
    t = time.time()
    result = run_pipeline_job(inputs.combined_pipeline_path, sources=build_sources_from_specs(regs), sinks=sinks)
    print(f"[{tag}] {len(result.executed_steps)} steps in {time.time() - t:.1f} s")
    pd = result.processing_data
    gc = pd["intensity_calibration"]
    ref = pd["intensity_calibration_reference"]
    fit = pd["intensity_calibration_fit"]
    out = {
        "tag": tag,
        "gc_q_nm": q_per_nm(gc["Q"]).ravel(),
        "gc_I": np.asarray(gc["signal"].signal).ravel(),
        "gc_units": str(gc["signal"].units),
        "gc_sigma": {k: np.asarray(v).ravel() for k, v in gc["signal"].uncertainties.items()},
        "ref_q_nm": q_per_nm(ref["Q"]).ravel(),
        "ref_I": np.asarray(ref["signal"].signal).ravel(),
        "ref_units": str(ref["signal"].units),
        "scale": float(np.ravel(fit["absolute_intensity_scale_factor"].signal)[0]),
        "scale_units": str(fit["absolute_intensity_scale_factor"].units),
        "diag": {k: float(np.ravel(fit[k].signal)[0]) for k in fit if k.startswith("absolute_intensity_fit")},
    }
    np.savez(HERE / f"gc_{tag}.npz", **{k: v for k, v in out.items() if isinstance(v, np.ndarray)},
             gc_sigma_combined=out["gc_sigma"].get("combined", np.array([])))
    (HERE / f"gc_{tag}.json").write_text(json.dumps(
        {k: v for k, v in out.items() if not isinstance(v, (np.ndarray, dict))} | {"diag": out["diag"]},
        indent=2), encoding="utf-8")
    return out


def make_scaled_backgrounds(ks=((1e-6, "k0"), (0.5, "k0p5"), (1.5, "k1p5"))) -> None:
    """Copies of the preprocessed empty furnace whose normalised signal is multiplied by k."""
    import shutil

    import h5py

    src = HERE / "proj" / "work" / "preprocessed" / "i22-977723_modacor.nxs"
    (HERE / "bgk").mkdir(exist_ok=True)
    for k, name in ks:
        dst = HERE / "bgk" / f"i22-977723_{name}.nxs"
        shutil.copy(src, dst)
        with h5py.File(dst, "r+") as h:
            for d in ("i0_channel_1_mean", "i0_channel_1_sem", "i0_channel_1_std"):
                h["modacor/normalization/" + d][...] = h["modacor/normalization/" + d][()] / k
            # The preprocessed file links into the master by a relative path; make every link absolute.
            links = []
            h.visit_links(lambda name: links.append(name)
                          if isinstance(h.get(name, getlink=True), h5py.ExternalLink) else None)
            for name in links:
                target = h.get(name, getlink=True)
                absolute = (src.parent / target.filename).resolve()
                del h[name]
                h[name] = h5py.ExternalLink(str(absolute), target.path)


if __name__ == "__main__":
    parser = ch.argument_parser(__doc__)
    parser.add_argument("tag", nargs="?", default="baseline",
                        help="name of this run, used in the output file names (work/i22_gcl_check/gc_<tag>.npz, "
                             ".json); the value make_backgrounds instead writes the scaled backgrounds and stops")
    parser.add_argument("background", nargs="?", default=None,
                        help="a preprocessed background file to use instead of the I22 example's own")
    args = parser.parse_args()
    if args.tag == "make_backgrounds":
        work_folder()
        make_scaled_backgrounds()
        sys.exit()
    o = run(args.background, args.tag)
    print(json.dumps({"scale": o["scale"], "scale_units": o["scale_units"], "gc_units": o["gc_units"],
                      "ref_units": o["ref_units"], "n_gc": int(o["gc_I"].size), "diag": o["diag"]}, indent=1))
