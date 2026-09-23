# BAM MOUSE example

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22872281.svg)](https://doi.org/10.5281/zenodo.22872281)

This example demonstrates the standard solid-sample correction workflow for
the BAM MOUSE SAXS/WAXS instrument. It uses one zirconia-composite sample and
its associated empty-instrument background, each represented in ten instrument
configurations.

## Packaged inputs

- `data/MOUSE_20260903_2_*_stacked_modacor.nxs`: sample batch 2, configurations
  123, 125, 127, and 160–166.
- `data/MOUSE_20260903_1_*_stacked_modacor.nxs`: corresponding empty-instrument
  background batch 1.
- `pipelines/MOUSE_solids.yaml`: pipeline used by the notebook for the standard
  plate-like solid sample.
- `pipelines/MOUSE_solids_operando.yaml`: operando pipeline with a separate
  static source, retained corrected 2D output, NaN masking for 2D display, and
  azimuthally averaged 1D output.
- `MOUSE_solids_operando.ipynb`: operando-oriented copy of the main notebook.
  It saves the corrected 2D signal and the 1D signal/Q data while exposing only
  one live 2D plot and one live 1D plot.

The files are already converted to the MoDaCor-ready stacked format. Geometry,
masks, flat fields, correction metadata, and measurement metadata are embedded
in each file. The upstream stacking/conversion procedure is described in the
notebook but is not part of this packaged example.

The data payload is licensed under CC BY 4.0; see `DATA_LICENSE.json` and
`DATA_LICENSE.txt`.

## Data availability

The notebook uses version 1.0.0 of the BAM MOUSE example dataset, archived on
Zenodo under the version-specific DOI
[10.5281/zenodo.22872281](https://doi.org/10.5281/zenodo.22872281). The tracked
`data-manifest.json` binds this example to the exact archive and records its
size, SHA-256 checksum, and the checksums of all extracted files.

The preferred citation is:

> Pauw, Brian Richard, Müller-Elmau, Johanna, & Blessmann, Finn Eric. (2026).
> *BAM MOUSE SAXS/WAXS example data for MoDaCor* (Version 1.0.0) [Data set].
> Zenodo. https://doi.org/10.5281/zenodo.22872281

## Running the example

If `data/` is absent, first run `python tools/data_repository.py download
BAM/MOUSE` from the repository root. This downloads and verifies dataset
version 1.0.0 from Zenodo.

Start Jupyter from the repository root or this directory, select the prepared
MoDaCor kernel, and run `MOUSE_solids_modacor.ipynb` from top to bottom. The
notebook finds `data/` and `pipelines/` automatically. Generated HDF5 results
and the server log are written below `work/output/`.

Run `MOUSE_solids_operando.ipynb` instead to exercise the static/dynamic
operando pipeline. Its generated HDF5 files and runtime log are written below
`work/operando_output/`.

The current default processes sample batch 2. For each configuration it follows
the background reference embedded in the sample file and verifies that the
referenced background has the same configuration number.

## Current validation status

Using MoDaCor 1.8.0, MOUSE data and manifest verification passes, all ten
sample/background pairs resolve to matching configurations, and the 42-step
pipeline prepares. A complete runtime-server run processed all ten
configurations successfully in approximately 30 seconds on the validation
system. It produced 11 files below `work/output/`: ten configuration-specific
`MOUSE_20260903_2_*_stacked_modacor_result.h5` files and
`modacor_server.log`. Runtime will vary with the system and storage device.
On 2026-09-22, the published archive was also downloaded through the manifest
into a clean checkout; all 20 inputs passed size and SHA-256 verification.

## Supplementary poster visualizations and testing

The notebooks under `supplementary/poster_2026/` create additional poster
graphics and exploratory comparisons. They are retained for reproducibility,
but they are not part of the main MOUSE data-correction example or its normal
validation path:

- `supplementary/poster_2026/MOUSE_166_capillary_correction_maps.ipynb`
  visualizes the attenuation-aware empty-capillary subtraction change on
  curvilinear qx/qy coordinates.
- `supplementary/poster_2026/MOUSE_poster_pipeline_export.ipynb` creates
  raw/styled DOT, editable draw.io, SVG, and correction-impact badge data for
  the pipeline diagram.
- `supplementary/poster_2026/MOUSE_166_correction_eyecatcher.ipynb` and
  `supplementary/poster_2026/MOUSE_125_correction_eyecatcher.ipynb` create
  configuration-specific raw vs corrected comparisons and detector-resolved
  effect maps.
- `supplementary/poster_2026/MOUSE_all_configurations_correction_comparison.ipynb`
  creates the shared-axis comparison across all ten configurations, including
  ±1 SEM bands.

These notebooks write only regenerable artefacts below
`work/supplementary/poster_2026/figures/`. That output tree is ignored by Git.
The retained poster results were originally processed on 2026-09-15 using
MoDaCor 1.8.0; the same provenance is recorded inside every notebook so a later
run with a newer version can be identified clearly.

## Known limitations and future review

- The notebook lists correction inputs whose uncertainty datasets are not yet
  available upstream.
- The main solids pipeline does not yet route capillary samples through the
  demonstrated capillary correction, and displaced-dispersant handling remains
  future work.
- Redistribution under CC BY 4.0 and retention of the embedded proposal and
  user metadata were reviewed and approved for version 1.0.0. This decision
  should be reviewed again before publishing a later version.
