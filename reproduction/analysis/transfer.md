# Reciprocal ETS1–RUNX1 measurements and independent VCaP sequence coverage

Supplementary Note 23 and Supplementary Figure 11 use deposited measurements. Run the commands from `reproduction/` with Python 3.11 and the CPU dependencies in `analysis/requirements-cpu.txt`. The commands below run without downloading anything once those dependencies are available.

```sh
python analysis/verify_package.py
python analysis/gcpbm.py
python analysis/calibrate.py
python analysis/geometry.py
python analysis/opportunity.py
python analysis/figure.py
python analysis/verify.py
```

## Input provenance

- GSE171734 contains four heterotypic full-length human protein microarray chambers (GSM5232900–903). The deposited cleaned spot measurements and Kompas alignment tables come from the authors' Zenodo file, MD5 `0f9cd1cfd693ff005116545adac869dc`. The `gc_sources.csv` ledger records each original table and its SHA-256. The analysis requires probe identity and paired spot positions; the fluorescence readout is in assay units. `python analysis/acquire_data.py gc` refreshes the derived input, optionally using `--zenodo FILE` with the downloaded source archive. [Martin et al.](https://doi.org/10.1093/nar/gkad872) · [Archived data](https://doi.org/10.5281/zenodo.8209036)
- GSE211138 contains the DHT-stimulated VCaP HOXB13 replicates and GSE28951 contains the VCaP ERG time-course series. `chip_sources.csv` identifies the GSM/SRX pairs, native hg38 peak files, treatment and uncompressed hashes. All three HOXB13 maps used 1 h DHT with DMSO. The main ERG context is 2 h DHT; 0 h and 18 h are separate conditions. `python analysis/acquire_data.py chip` downloads the deposited ChIP-Atlas hg38, Q<1e–5 calls and GEO sample metadata. [HOXB13 study](https://doi.org/10.1093/nar/gkae653) · [ERG study](https://doi.org/10.1038/emboj.2012.112) · [ChIP-Atlas processing](https://github.com/shinyaoki/chipatlas/blob/master/documents.md)
- `held_hg38_windows.csv.gz` archives 3,890 candidate windows before removing 18 with ambiguous bases. To rebuild run `python analysis/geometry.py --genome /path/to/hg38.2bit`. The native UCSC file has 835,393,456 bytes and MD5 `dcc3ea27079aa6dc3f9deccd7275e0f8`. The optional `--genome` argument to `verify.py` checks 301 sequences with a second reader (Biopython 1.86). The control cohort uses the deposited native hg19 data under `data/occupancy`. [UCSC hg38](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/)

## Result tables under data/transfer

| Tables | Contents |
|---|---|
| gc_cohort_audit.csv, gc_design.csv | Inclusion decision for all 3,197 named parents, physical edit assignment, site identities, sequence groups and folds |
| gc_parent_contrasts.csv.gz, gc_factorial.csv, gc_reciprocal.csv | Per-parent measurements, grouped contrasts and rank agreement across reciprocal readouts |
| gc_predictions.csv.gz, gc_prediction_metrics.csv | Held-family primary and reversed-spot predictions and errors |
| gc_calibration_inner.csv, gc_calibration_weights.csv | Loss for all 21 candidate weights and selected value in each of 20 exploratory nested fits |
| gc_calibration_results.csv, gc_calibrated_predictions.csv.gz, gc_balanced_direction.csv | Held-out calibration performance, comparison with direct response, and positive/negative-recall balance |
| geometry_windows.csv.gz, geometry_coverage.csv | All eligible windows and two-tier motif counts by cohort |
| geometry_matches.csv, geometry_balance.csv, geometry_estimates.csv | The matched cohorts and prespecified availability flag. Rows below the threshold have no inferential interval |
| geometry_opportunity.csv | Exact enumeration of within-window relative shifts, expected prevalence and conditional zero-count probabilities |
| ../Source_Data_Supplementary_Figure_11.csv | Numeric input to all four panels, including each plotted sequence group |

Only the signal comparisons in `common_three` use three shared spots for all DNA classes. A/B spot halves in the prediction test concern wild-type and single-mutant probes, which have four measurements per orientation. Factorial double-mutant contrasts are left blank for those prediction-only rows. `data/study_design/array_spot_layout.md` documents the physical spot-replicate layout verified before scoring. The within-family microarray comparison and the independent genomic coverage test follow `data/study_design/transfer_specification.md`, while nested convex weighting and the circular-shift motif-opportunity calculation follow `data/study_design/calibration_specification.md`. Intervals apply to the observed sequence groups or genomic blocks conditional on the source experiments.
