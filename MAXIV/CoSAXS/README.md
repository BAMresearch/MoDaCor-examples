# MAX IV CoSAXS operando electrochemistry: M2 prototype

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25565999.svg)](https://doi.org/10.5281/zenodo.25565999)

A first working MoDaCor correction of the CoSAXS operando beamtime (proposal 20260898, 8–10 December 2026,
18 keV), adapted from the [DLS I22 example](../../DLS/I22/README.md). It corrects a few frames of Cell 6 in SAXS and
WAXS against the dry empty Risse cell, and puts them on an absolute scale from one glassy-carbon standard. It is
milestone M2 of the project plan, as a prototype: it runs correctly, but its calibration is not yet accepted.

**Draft.** This is work in progress, shared early. Settings marked provisional below are not final.

## Data and references

As in the other examples, the data live in `data/` next to this file: Git ignores that folder and tracks only
`data-manifest.json`, which lists every file with its size and SHA-256 (see [DATA_POLICY.md](../../DATA_POLICY.md)).
The collection holds exactly what the scripts here read, about 1.1 GB in 83 files, laid out as the beamline wrote it:

- `raw/` and `raw/day_one/`: 20 scans, namely those in the table under [Measurements](#measurements), the four
  calibrants (LaB6 133760, AgBh 133766, CeO2 138039, AgBeh 138044) and the darks 133770, 138045 and 140550. Per
  scan: the master file, `_eiger.h5` (SAXS), `_pilatus.h5` (WAXS) and `_pcap.h5` (monitors), unchanged. The
  beamline's `_scientific_metadata.h5` files are left out: nothing here reads them, and their free-text scan
  descriptions name a person.
- `process/`: the beamline's `.poni` files and `.edf` masks (day-one LaB6 on WAXS, AgBh on SAXS).
- `masks/`: the masks drawn by hand in DAWN per detector and sample position (`<detector>_<position>_drawn_mask.h5`,
  `entry/mask/mask`, any nonzero value masked; `import_dawn_masks.py`). **Not in data release 1.0.0** yet; they
  belong in the next version. Without them the example uses the beamline masks and warns.
- `SRM3600_table1.dat`: NIST SRM 3600, Table 1 of the certificate (tab-separated, no header, Q in 1/Å, I in
  1/(m sr), i.e. the certified values × 100, and a σ column; here a flat 5 %).
- `Glassy Carbon L average.dat`: the GC L reference curve, the APS USAXS average the I22 example uses (tab-separated,
  42 header lines, Q in 1/Å, I and σ in 1/(cm sr)); the same file as in the I22 data.

The collection is archived on Zenodo as version 1.0.0, under the version-specific DOI
[10.5281/zenodo.25565999](https://doi.org/10.5281/zenodo.25565999), and licensed CC BY 4.0 (`DATA_LICENSE.txt`).
If `data/` is absent, run `python tools/data_repository.py download MAXIV/CoSAXS` from the repository root: it
downloads the archive, checks its size and SHA-256 against `data-manifest.json`, and unpacks it here. Please cite:

> Pauw, Brian Richard, Cerny, Alain Thomas, Smith, Andrew, Doutch, James, Snow, Tim, & Plivelic, Tomás S. (2026).
> *MAX IV CoSAXS SAXS/WAXS operando battery-cell example data for MoDaCor* (Version 1.0.0) [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.25565999

To use other copies, set these environment variables:

| Variable | What | Default |
|---|---|---|
| `COSAXS_DATA` | A folder with `raw/` and `process/` as above, for example the whole beamtime folder | `data` |
| `COSAXS_GCL_REFERENCE` | The GC L reference curve | `data/Glassy Carbon L average.dat` |
| `COSAXS_SRM3600_REFERENCE` | The SRM 3600 table | `data/SRM3600_table1.dat` |

## Running

Every script explains itself with `--help`: what it is for, what it reads and writes, and its options. Run them from
the MoDaCor development environment (Python 3.12 or later, with `hdf5plugin` and `xraylib`):

```bash
python make_pipeline.py          # writes both pipeline YAMLs (production and comparison)
python run_prototype.py --frames 5   # production pipeline; add --full-output for frame 0's detector maps (about 2 GB)
python run_prototype.py --frames 3 --comparison   # both standards: work/output_comparison/
python identity_check.py         # sample = empty cell must give exactly zero
python plot_prototype.py         # calibration check (from the comparison run) and Cell 6 curves
python ring_check.py             # implied distance per calibrant ring (source of RING_DISTANCE_M)
python ring_residuals.py         # every ring on the adopted geometry, per reflection and azimuthal sector
python sample_plane.py           # Cell 6's electrode plane from its current collector's Al (111) ring
python plot_mask_overlay.py --compare   # GC L's WAXS with the mask on top; shadow test across measurements
python prepare_dawn_masks.py            # NeXus files for drawing a mask per position in DAWN
python import_dawn_masks.py             # the drawn masks into data/masks/ (mask only, gzip)
python agbeh_waxs_check.py       # silver behenate d-spacings on WAXS
python q_scale_fits.py           # both glassy-carbon fits: .poni geometry, ring distances, nominal d (about 3 min)
python srm_shape.py              # the SRM 3600 shape against its table and against GC L
python diagnostics.py            # one-change variants around the baseline (about 7 min)
python i22_gcl_check/run_gc.py baseline   # GC L in the I22 example (about 1 min, ~30 GB); see the folder
python i22_gcl_check/compare_cosaxs.py    # GC L at CoSAXS and I22 against the same reference
python -m pytest tests
```

`run_prototype.py` prepares the inputs once (in `work/`, about 150 MB), runs the whole pipeline for frame 0
(production 101 steps, about 35 s; comparison 133 steps, about 55 s), then reruns only the 39 sample steps for each
further frame (about 2 s each), so every frame keeps its identity while the references are corrected once. Peak
memory is about 30 GB, set by frame 0's reference lanes, which hold whole frame stacks at full detector size with
their uncertainties; the per-frame reruns do not add to it. Per frame, only the 1D result is written (about 1 MB).

Every prepared file (geometry, mask, preprocessed measurement) is named by a fingerprint of its inputs and settings
(`cosaxs_helpers.fingerprint`), so a diagnostic variant never overwrites the baseline's files, and `summary.json`
lists the exact files a result came from.

## Two pipelines

- `pipelines/CoSAXS_SAXS_WAXS_risse_operando.yaml`, **production**: one intensity calibration,
  `make_pipeline.CALIBRANT`, applied to SAXS and WAXS. Now `"srm"` (NIST SRM 3600: certified curve and thickness);
  `"gcl"` switches to GC L.
- `pipelines/CoSAXS_calibration_comparison.yaml`, **comparison**: both standards fitted; the first one's scale is
  applied, the other is put on that scale as a check. The diagnostics and the shape studies use it.

Which standard stays in production is still open: GC L fits its reference flat at CoSAXS and at I22, but its
thickness is not yet confirmed; the SRM 3600 is certified, but this coupon's curve deviates by ±3 % in shape from
its certified table (inside the certified 6.25 %).

## What is where

| File | Content |
|---|---|
| `cosaxs_helpers.py` | Manifest of the measurements, with each one's sample plane (`SAMPLE_Z_M`); detector distances (`RING_DISTANCE_M`); `.poni` → MoDaCor detector frame; masks (beamline `.edf` ∪ hot pixels from the dark 140550); preprocessing: frames copied unchanged, count times, dark-corrected monitors as `(N,1,1)`, transmissions with their uncertainty sources kept apart |
| `make_pipeline.py` | Writes both pipeline YAMLs. Step blocks substitute whole values only, so every lane's paths are spelled out by this script; edit it, not the YAML |
| `run_prototype.py` | `run(variant, comparison=...)`: runs a pipeline, writes `work/output/` or `work/output_comparison/` (1D curves, calibration fits, a geometry check of MoDaCor's maps against independent formulas, the systematic budget) and the diagrams |
| `identity_check.py`, `plot_prototype.py` | The empty-cell identity test; the calibration and Cell 6 plots |
| `plot_cell_saxs_waxs.py` | Cell 6's corrected SAXS and WAXS on one log-log plot, one frame or the mean of several, with the overlap ratio: `work/output/` |
| `ring_check.py` | The distance each ring of AgBh, LaB6 (day one) and CeO2, AgBeh (day two) implies, independent of the starting distance; `q_scale_fits.py` turns these into `RING_DISTANCE_M`: `work/ring_check/` |
| `ring_residuals.py` | Every reflection inside each detector's coverage on the adopted geometry, with ring radii in four azimuthal sectors (beam centre, ellipticity) and a joint fit of distance and λ/a: `work/ring_residuals/` |
| `sample_plane.py` | Cell 6's sample plane from the Al (111) ring of its current collector, on the calibrant-plane geometry, and the check that the adopted plane puts the ring at its nominal q: `work/sample_plane/` |
| `plot_mask_overlay.py` | GC L's summed WAXS frames with the pipeline's mask on top, and each pixel's ratio to the azimuthal median at its q, which shows unmasked shadows; `--compare` does the ratio for five measurements: `work/mask_check/` |
| `prepare_dawn_masks.py` | NeXus files for drawing a mask per sample position and detector in DAWN: summed frames of GC L (Risse) and SRM 3600 (coin cell), the isotropy ratio and the current mask: `work/dawn_masks/` |
| `import_dawn_masks.py` | Copies the masks drawn in DAWN (`work/dawn_masks/*_mask.nxs`, 12–22 MB with the image) into `data/masks/` as the mask alone, gzip-compressed (about 31 KiB), with where each came from |
| `data-manifest.json` | The data collection's files, sizes and SHA-256 (`tools/data_repository.py update-manifests MAXIV/CoSAXS`) |
| `agbeh_waxs_check.py` | The silver behenates' d001 measured on WAXS (q scale from LaB6 and CeO2): day one 5.949 nm, day two 5.846 nm: `work/agbeh_waxs_check/` |
| `q_scale_fits.py` | Both glassy-carbon fits with the `.poni` geometry, the ring distances (`q_rings`, now the default) and nominal d-spacings; checks that `RING_DISTANCE_M` is up to date: `work/q_scale_fits/` |
| `srm_shape.py` | The SRM 3600 against its certified table (log-log and ratios), against GC L, and with the certificate's flat background: `work/srm_shape/` |
| `diagnostics.py` | One-change variants around the baseline (geometry, SRM background, c, coin-cell distance): `work/diagnostics/` |
| `i22_gcl_check/` | Cross-check: reruns the I22 example's combined pipeline with the I22 helpers of the checked-out commit (nothing written in `DLS/I22`), and compares GC L with CoSAXS against the same reference file: `work/i22_gcl_check/`. The numbers in the project report were made with the I22 helpers before the R18 merge |
| `diagrams/overview.svg` | Hand-drawn overview of the correction pipeline |
| `diagrams/pipeline_*.svg`, `pipeline.mmd`, `pipeline.drawio` | The exact expanded graph of the production pipeline, rendered by MoDaCor; `diagrams/comparison/` the same for the comparison pipeline |

## Measurements

| Role | Scans | Period | Position |
|---|---|---|---|
| Sample: Cell 6, run "4-sod-800" | 138261, frames 0–4 (0.1 s) | P3 | Risse; electrode 5.5 mm downstream of the calibrant plane |
| Background: dry empty Risse cell | 140549, frames 0–19 | P3 | Risse |
| Empty beam: transmission reference, background of both standards | 138048 (100 frames for the ratio, 20 for the detector) | P3 | Risse |
| GC L (1.0 mm assumed) | 138040, 11 × 1 s | P3 | Risse |
| SRM 3600 (1.055 mm) | 133767–133769, 15 × 0.1 s | P2a | coin cell |
| Empty beam P1: P2a transmission reference | 133743–133749 (monitors) | P1 | coin cell |

## Sample planes

The detector distances are calibrated on calibrants, so the lab origin of each position is the plane where its
calibrants sat. A measurement whose scatterer sits elsewhere along the beam says so in its preprocessed file, as the
NeXus translation `/entry/sample/transformations/sample_z` (NXtransformations, along the beam, positive downstream,
in m). Each geometry lane belongs to one measurement and reads that translation (MoDaCor's
`XSGeometryFromPixelCoordinates` with a NeXus `sample_z_override`), so the measurement gets its own q, solid angle
and polarisation maps. The cell's SAXS and WAXS lanes read the same value, because the detectors do not move
relative to each other. The empty cell is subtracted pixel by pixel and so takes the cell's geometry.

Cell 6's electrode sits **5.5 mm downstream** of the day-two calibrant plane (`sample_plane.py`, 26 Dec). The Risse
cell is, upstream to downstream: PEEK, adhesive, PET, 300 nm Al, then a steel spring, a spacer, sodium and two
glass-fibre separators (all with a hole, out of the beam), the active material, a carbon-coated Al foil (10 µm Al),
300 nm Al, PET, adhesive, PEEK. The rolled foil directly behind the active material gives a sharp, textured
Al (111) ring that the dry empty cell lacks; on the calibrant-plane geometry it sits at 26.572 nm⁻¹ with the
beamline mask, 1.12 % below 26.874 nm⁻¹ (a = 0.40495 nm, nominal), which puts it 5.47 mm closer to the detectors;
with the mask drawn for the Risse position, which cuts part of the textured arc, at 26.587 nm⁻¹ (5.20 mm). With the
adopted 5.5 mm, the corrected WAXS shows it at 26.90 nm⁻¹ (+0.1 %). The value is provisional, about ±0.5 mm (WAXS q scale, beam centre on a
40° arc, the foil's unknown alloy and stress), until the positions are measured in the lab and triangulated at the
next beamtime. For Cell 6 it changes WAXS q by 1.1 % and the WAXS solid angle by 2.4 %; SAXS by 0.16 % and 0.3 %.
The standards are assumed to sit in their calibrant planes.

## Results (22 December 2026, updated 26 December)

- **Identity test passes:** with the empty cell as the sample, SAXS and WAXS are exactly zero.
- **Units:** the cell result is (dΣ/dΩ)·d in 1/sr, the scattering probability per solid angle, because the
  content thickness comes only in milestone M3.
- **Geometry.** The day-one silver behenate (behind the beamline's SAXS `.poni`) shows d001 = 5.949 nm on the
  LaB6-calibrated WAXS, 1.9 % above 5.838 nm; the day-two batch 5.846 nm. Each detector at each position therefore
  takes its distance from its own calibrant: SAXS 3.4932 / 3.5056 m, WAXS 0.4391 / 0.4557 m (coin cell / Risse).
  The two offsets (12.4 and 16.6 mm) agree to 0.12 % of the SAXS distance.
- **Rings on that geometry** (`ring_residuals.py`, 23 Dec; this is the q scale at the calibrant plane, see
  [Sample planes](#sample-planes) for the cell): every reflection inside the detectors' coverage (AgBh
  and AgBeh orders 1–4 on SAXS; LaB6 (100)–(200) to 30 nm⁻¹ and CeO2 (111), (200) on WAXS, the next ones lie
  beyond the mask) is within 0.07 % of its expected q, without a trend over q. On WAXS, ring radii in opposite
  azimuthal sectors agree to within 0.07 % (under half a pixel), so the `.poni` beam centre holds; on SAXS the
  mask leaves no opposite sectors, so the SAXS beam centre is not tested. A joint fit of distance and λ/a gives
  LaB6 +0.49 ± 0.15 % and CeO2 +0.61 %, consistent with literature (or 18.00 keV) to about 0.5–1 %, since that
  shifts the rings against each other by only about 0.03 %.
- **Scales** (frame 0): SRM 3600 1.867 × 10⁻¹² (fit 0.2–2.0 nm⁻¹), GC L 1.970 × 10⁻¹² (0.12–2.0 nm⁻¹);
  **GC L / SRM 3600 = 1.055**, outside the 2.58 % SRM budget. With the first prototype's `.poni` geometry and P1
  background it was 1.064.
- **Shapes.** GC L fits its reference flat (0.62 % rms), as at I22. The SRM 3600 rises smoothly from 0.96 to 1.01
  of its certified curve over 0.08–2 nm⁻¹; the certificate's flat-background step does not remove that, and the
  measured SRM 3600 / GC L ratio is flat where the reference ratio is not, so the difference most likely lies
  between this coupon and its table (the ratio argues against a shared instrument response, though the two
  standards sat at different positions on different days).
- **Diagnostics** (GC L / SRM 3600): without c 1.059; SRM 3600 on the P1 background 1.055 (but it falls to 0.71 of
  its curve below 0.15 nm⁻¹), without background 1.057; coin-cell distance ±1 % 1.066 / 1.044.
- SAXS and WAXS of Cell 6 meet without an adjustable factor, but WAXS lies about 5 % low in the overlap
  (1.7–4.4 nm⁻¹; WAXS / SAXS median 0.95 for frames 0–4, 0.948 before the cell's sample plane was added). The
  sample plane moves WAXS intensity down by 2.4 % (solid angle) and its q up by 1.1 % on a steep curve, which nearly
  cancel there. Candidate causes: the Pilatus sensor and threshold, the Eiger's settings. The electrolyte's liquid
  peak is near 15 nm⁻¹; the sharp peak at 26.87 nm⁻¹ is Al (111) of the current collector.
- **Masks per sample position** (26 Dec): GC L and CeO2 at the Risse position showed a sharp shadow on the left of
  the Pilatus that the beamline mask did not cover, from about 15 nm⁻¹ outward, where they reach only about 16 % of
  the intensity at the same q elsewhere (`plot_mask_overlay.py --beamline-mask`). The shadow depends on the
  position: at the coin-cell position, closer to the flight-tube entrance window, SRM 3600's WAXS is nearly
  unshadowed, and neither SAXS position shows a shadow. So each detector and position has its own mask, drawn by
  hand in DAWN (`prepare_dawn_masks.py`, `import_dawn_masks.py`) and combined with the beamline mask and the hot
  pixels; each measurement takes the mask of its position. At the Risse position the WAXS mask adds 18.8 % of the
  detector (66.8 % masked in all); inside it 1.9 % of GC L's pixels fall below 0.9 of their q's median, against
  20 % before. The other three masks add almost nothing. Effect on Cell 6 (mean of frames 0–4): the WAXS is
  unchanged below 20 nm⁻¹ and 18 % higher at 20–22.5 nm⁻¹, 50–60 % higher at 22.5–27 nm⁻¹; it now ends at
  27.3 nm⁻¹, where the valid region at the Risse position ends, so the 38 negative points at 30.2–31.4 nm⁻¹ (all in
  the shadow) are gone. The SRM 3600 scale and the SAXS–WAXS overlap (0.953) do not change.
- **Direction-dependent effect in the valid WAXS region** (26 Dec): inside the unshadowed region the ratio to the
  azimuthal median runs from slightly above 1 at the top of the Pilatus to slightly below 1 at the bottom, at both
  positions. Not yet explained.

## Provisional choices

All are written into every output file (`provenance` attributes) and listed in `cosaxs_helpers.PROVISIONAL`:

- PandA monitors are mean analogue levels, declared as count/s so the units close as at I22; the absolute scale
  absorbs the gain.
- Monitor darks subtracted per period; P2a uses the P1 empty-beam ratio with a 0.5 % transfer uncertainty.
- Absorption transmission T_a = c T_d, with c = T_d^−(1 − μ_photo/μ_total) from xraylib, assuming the 2 mm
  beamstop diode catches no scattered photons; 30 % of c − 1 as uncertainty. Cells: c of the content only; empty
  cell and empty beam c = 1.
- Geometry: beam centres and pixel pitch from the day-one `.poni` files, untilted; distances from the calibrant
  rings (above). `.poni` support in MoDaCor itself: BAMresearch/MoDaCor#169. Cell 6's sample plane 5.5 mm
  downstream of the calibrant plane **provisional**; the standards and the empty cell assumed in their calibrant
  planes.
- Detector basis: fast axis horizontal. Eiger 450 µm Si; Pilatus 450 µm Si **unconfirmed**; absolute efficiency.
  Polarisation fraction 0.99 **unconfirmed**.
- GC L thickness 1.0 mm **unconfirmed**.
- Stage 0 uncertainties only. The shared monitor sources (the Cell 5 event, the P2 transfer) are kept as separate
  keys, not propagated as shared sources. The full source table, per segment, is written to `summary.json`
  (`systematic_budget`); its rows are not combined into one number.
- The scattered-photon factor c is computed per frame, from that frame's transmission, so a frame's result does not
  depend on which other frames are processed with it.

## Not yet done

The choice of the production standard; the drawn masks in a new version of the data release;
the measured sample positions (lab, January 2027; triangulation at the next beamtime); a ring-calibration module with one detector frame and the offset Δz
(M4–M6); content thickness (M3); frame → electrochemistry matching and chunked production (M1, M7); the
self-absorption bound for WAXS; augmenting T_d from the detectors' scattered photons.

The ring scripts (`ring_check.py`, `agbeh_waxs_check.py`, `ring_residuals.py`, and the ring part of
`q_scale_fits.py`) are temporary: they go once MoDaCor fits calibrant rings itself.
