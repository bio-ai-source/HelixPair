# Biological validation using public data

Main Fig. 8 and Supplementary Note 22 are reproducible with the files in this package. Run these commands from the repository’s `reproduction/` directory with Python 3.11 on CPU.

```sh
python -m pip install -r analysis/requirements-cpu.txt
python analysis/verify_package.py
python analysis/sox_tests.py
python analysis/chip_transport.py
python analysis/atlas_coverage.py
python analysis/figure_data.py
python analysis/figure8.py
python analysis/check_evidence.py
```

Verify release checksums on extraction before rebuilding outputs. Table verification and figure regeneration are deterministic with the pinned analysis libraries.

## Deposited inputs

- `data/occupancy/inputs/sox_counts.csv.gz` contains repeat-specific integer counts of unbound U, Sox-bound S, Oct4-bound P and doubly bound D states. All 324 intended inserts are represented for each complete reaction. `sox_runs.csv` gives 52 SRA run IDs, original FASTQ names/MD5 and the digest of each parent run-count file. These per-insert counts derive from public GSE85122 reads. The analysis reconstructs every total using counts from the named repeat. To recover the input from public reads, use the [raw-data download and cleaning instructions](../data_prep/README.md). [Coop-seq](https://doi.org/10.1093/nar/gkw1198)
- `ng_emsa.csv` contains the relevant idealized and Nanog values as reported in supplementary workbook File006, with original replicate counts, SDs and workbook SHA-256. Install `xlrd==2.0.2` to re-extract via `python analysis/prepare_emsa.py` or provide a downloaded workbook via `--xls`. Values of 0.01 can denote the authors' detection floor. [Single-probe EMSA](https://doi.org/10.1093/nar/gks153)
- `peak_sources.csv` links each author-called native hg19 BED to GEO and records its SHA-256. All seven original compressed BED files and sample metadata are included. `python analysis/acquire_peaks.py` refreshes them from GEO. [Kron et al.](https://doi.org/10.1038/ng.3930) · [Bose et al.](https://doi.org/10.1038/nature22820)
- `hg19_windows.csv.gz` stores exact reference windows for the control-defined primary and three held-control layouts. The full genome is an optional acquisition. Run `python data_prep/fetch.py hg19 --dest ../raw-cache` then `python analysis/chip_transport.py --genome ../raw-cache/hg19.2bit` to rebuild windows. The native UCSC file is 816,241,703 bytes, MD5 `bcdbfbe9da62f19bee88b74dabef8cd3`. BED coordinates are zero-based and right-exclusive. A centre at m defines [m−200,m+201). [UCSC hg19](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/)
- `xie_s2c.csv` contains the 93 cell-line/motif entries and the workbook hash. Supply the published S2 workbook to `atlas_coverage.py --workbook FILE` to regenerate it. This exploratory coverage check uses TF identities, barcode and batch; the table is not a graded target for the atlas coupling score. [Xie et al.](https://doi.org/10.1038/s41586-025-08844-z)

## Result tables

| File in data/occupancy | Contents |
|---|---|
| mutation_core_blocks.csv, mutation_summary.csv | Four per-core genotype-by-geometry contrasts and sensitivities to threshold or continuity correction |
| transfer_folds.csv, transfer_edges.csv.gz | Donor/target identities, zero shared training/target inserts including normalization, all 5,658 possible edit rows, eligibility and forecasts |
| transfer_metrics.csv | Direction, MAE, differences, conditional geometry-block intervals, leave-one-identity ranges |
| emsa_transport.csv | Separate probe panels and both reaction repetitions |
| chip_inventory.csv, chip_loci.csv.gz, chip_pairs.csv.gz | Locus ascertainment, exposures, outcomes and matched genomic coordinates in every layout |
| chip_balance.csv, chip_estimates.csv | Covariate balance, replicate retention and untreated-holdout sensitivity |
| chip_geometry.csv, chip_geometry_contrast.json | Observed motif prevalence and prespecified eligibility of the contrast |
| atlas_cell_coverage.csv | All 190 count-supported assay rows and exact-pair coverage |
| ../Source_Data_Figure_8.csv | Tidy plotted data, panel labels and interval units |

The negative-target-monomer comparator and the Supplementary Table S2c coverage crosswalk provide additional baselines and denominator checks. The analysis specification and endpoint definitions are detailed in [occupancy_specification.md](../data/study_design/occupancy_specification.md) and [occupancy_scoring.md](../data/study_design/occupancy_scoring.md).
