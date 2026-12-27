"""M2 identity test: with the empty cell as the sample, the corrected result must vanish (plan §5, §7).

The empty-cell file is passed as the sample, so sample and background branches see identical frames, monitors and
transmissions; the nonzero instrument background must cancel exactly, in SAXS and WAXS.
"""

from __future__ import annotations

import sys

import numpy as np

import cosaxs_helpers as ch
from modacor.io.runtime_support import build_sources_from_specs
from modacor.runner import run_pipeline_job
from run_prototype import HERE, PIPELINE, source_specs


def main() -> int:
    ch.argument_parser(__doc__).parse_args()
    prep = ch.prepare(HERE / "work")
    sources = build_sources_from_specs(source_specs(prep, prep.measurements["empty_cell"]))
    pd = run_pipeline_job(PIPELINE, sources=sources).processing_data
    ok = True
    for key in ("sample", "waxs_sample"):
        sig = pd[key]["signal"]
        values = np.asarray(sig.signal, dtype=float)
        background = np.asarray(pd["background" if key == "sample" else "waxs_background"]["signal"].signal, dtype=float)
        worst = float(np.nanmax(np.abs(values)))
        print(f"{key}: max |I| = {worst:.3g} {sig.units} (the background map before subtraction is nonzero: max {np.nanmax(np.abs(background)):.3g}, masked pixels included)")
        ok &= worst == 0.0
    print("identity test", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
