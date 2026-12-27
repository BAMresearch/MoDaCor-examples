"""Import the masks drawn in DAWN into the example's data collection, one per detector and sample position.

The masks were drawn by hand in DAWN (maintainer, 26 December 2026) on the files ``prepare_dawn_masks.py`` writes:
GC L at the Risse position, SRM 3600 at the coin-cell position. DAWN stores the image it was drawn on beside the
mask, which makes each file 12-22 MB; this keeps only the mask, gzip-compressed (lossless), with where it came from,
in ``data/masks/<detector>_<position>_drawn_mask.h5`` (``entry/mask/mask``, int8, any nonzero value masked; written
as 0 and 1). ``cosaxs_helpers.prepare`` combines it with the beamline ``.edf`` mask and the hot pixels from the dark
scan into the mask of each detector and position.

The drawn masks are not yet in the published data release (10.5281/zenodo.25565999, version 1.0.0); they belong in
the next version. Without them the example falls back to the beamline mask, with a warning.

Usage: python import_dawn_masks.py [--source work/dawn_masks]
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

import cosaxs_helpers as ch
from prepare_dawn_masks import POSITIONS

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = ch.argument_parser(__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "work" / "dawn_masks",
                        help="folder with the masks saved from DAWN, <position>_<detector>_<specimen>_mask.nxs")
    args = parser.parse_args()
    for position, (specimen, tag, scans) in POSITIONS.items():
        for det in ("saxs", "waxs"):
            source = args.source / f"{position}_{det}_{tag}_mask.nxs"
            with h5py.File(source, "r") as f:
                drawn = f["entry/mask/mask"][()] != 0  # any nonzero value is masked
                regions = sorted(f["entry/region"]) if "entry/region" in f else []
            if drawn.shape != ch.SHAPES[det]:
                raise ValueError(f"{source.name}: shape {drawn.shape}, expected {ch.SHAPES[det]}")
            out = ch.DRAWN_MASKS[(det, position)]
            out.parent.mkdir(parents=True, exist_ok=True)
            provenance = {
                "drawn_with": "DAWN, by hand (maintainer), 26 December 2026",
                "drawn_on": f"{specimen}, scans {', '.join(str(s) for _, s in scans)}, summed frames "
                            f"(prepare_dawn_masks.py: {position}_{det}_{tag}.nxs)",
                "source_file": source.name,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "dawn_regions": regions,
                "convention": "any nonzero value is masked",
                "masked_fraction": float(drawn.mean()),
            }
            with h5py.File(out, "w") as f:
                ds = f.create_dataset("entry/mask/mask", data=drawn.astype(np.int8), compression="gzip",
                                      compression_opts=9)
                ds.attrs["convention"] = "any nonzero value is masked"
                f["entry"].attrs["provenance"] = json.dumps(provenance)
            print(f"{out.relative_to(HERE)}: {drawn.mean():.1%} masked, {out.stat().st_size / 1024:.0f} KiB "
                  f"(from {source.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
