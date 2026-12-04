# Reproduce the HelixPair analyses

From the repository root, use Python 3.11 in a virtual environment and run the accession and atlas analysis. [Using HelixPair with new measurements](../docs/usage.md)

```sh
cd reproduction
python -m pip install -r analysis/requirements-cpu.txt
python reproduce.py quick --work ../../helixpair-runs
```

Each run verifies the SHA-256 manifest, makes a new working copy and regenerates the tables named below. It compares them against the distributed values (relative tolerance 10⁻⁶, absolute tolerance 10⁻⁷) and writes step logs and a `replay_report.json` with the comparison results. The five CPU workflows run offline after their dependencies are installed. Replace `quick` in the command above with the desired workflow.

| Workflow | Starting inputs | Results |
|---|---|---|
| `quick` | ERR943321 FASTQ, published atlas workbook, fitted single-factor contrasts and reference gate measurements | Supplementary Fig. 9, 980 atlas decisions, paired reference comparisons, earlier-study rankings and workbook checks |
| `figures` | Model summaries and four-state measurements | Figs. 2–4 and 7, 587 panel values and a label check on the Fig. 1 schematic |
| `decision` | Finite-panel simulation parameters and atlas reference estimates | Figs. 5–6, 6,912 finite-panel trials, fixed-budget yields and 491 Fig. 6 source rows |
| `biology` | Four-state counts, mobility-shift measurements, microarray observations and genomic windows | Fig. 8, Supplementary Fig. 11 and their source tables |
| `pou-partners` | Held-out donor forecasts and additional four-state counts from GSE85122 | Nine Sox2–POU comparisons in Supplementary Note 24 and Table 52, including 4,405 edit observations across repetitions R2–R5 for three partners |
| `models` | CAP reads, site annotations, single-factor checkpoint and Coop-seq features and folds | Reduced-budget family-disjoint CAP retraining (138 model-by-pair rows) and Coop-seq model comparison (48 rows), using the model environment below |

For a quick numerical check, `data/binding/accession_result.json` in the working copy gives a log count-rate contrast of 0.145163 at the 0-bp gap, from 77,768 eligible inserts. For the atlas, the fitted reference reaches the threshold for 47 of 190 count-supported pairs. Including the two training-gated perturbations raises this to 138. Fifty pairs exceed the primary reference bank and 25 exceed the broader bank that also includes classification-only perturbations. [Pair-level comparisons](data/binding/atlas_reference_comparison_pairs.csv) · [Figure 6 source data](Source_Data_Figure_6.csv)

## Model training and Table 1

For `models`, install the PyTorch 2.11.0 build for your device in a separate Python 3.11 environment. Then install the remaining training dependencies and run the workflow from `reproduction/`. The model environment file also lists packages for optional analyses. [Model environment](analysis/requirements-models.txt)

```sh
python -m pip install numpy==2.4.6 pandas==3.0.5 scipy==1.17.1 scikit-learn==1.9.0 threadpoolctl==3.6.0
python reproduce.py models --work ../../helixpair-runs
```

The full-budget Table 1 results are supplied as ensemble scores and paired contrast intervals in the `Held-out prediction` and `Held-out contrasts` worksheets. The corresponding per-read predictions, ensemble checkpoints and end-to-end training entry point are not distributed. [Supplementary Data 1](Supplementary_Data_1.xlsx)

## Additional data and model checks

The raw-data guide lists the source accessions and preprocessing rules. To download and recount the additional Sox2–POU panel, run the following from `reproduction/`. [Raw-data preparation](data_prep/README.md) · [Supplementary Table 52 source data](Source_Data_Supplementary_Table_52.csv)

```sh
python data_prep/fetch.py coop-additional --dest ../../raw-cache
python data_prep/clean_coop.py --panel additional --fastq-dir ../../raw-cache --out ../../additional_verified.csv.gz
```

The following optional analyses write outputs in place. Run them in a working copy with the model environment. The first command recalculates the selected-read statistics on the supplied sequence prefixes. The second independently resamples reference contrasts for seven pairs.

```sh
python analysis/replicate_check.py
python analysis/recheck_references.py --max-draws 64000000
```

For the three target-labelled pilot pairs, `analysis/target_comparison.py` uses the compressed `data/binding/target_labels/paired.pt.gz` and the supplied MODER fits. Install the PyProBound commit in `analysis/requirements-models.txt`. To refit MODER, also run `bash analysis/fit_moder.sh /absolute/path/to/moder` before the two commands below. [MODER version 1.0.1](https://github.com/jttoivon/MODER/tree/c485231e5b468ae509306e1aaeebaa0f3004572d) · [PyProBound source](https://github.com/BussemakerLab/PyProBound/tree/3422c04c53a3138ac9a495c23edf4fda27d43454)

```sh
python analysis/target_comparison.py
python analysis/geometry_comparison.py
```

The [atlas workbook](Supplementary_Data_2.xlsx), [Fig. 8 source data](Source_Data_Figure_8.csv) and [Supplementary Fig. 11 source data](Source_Data_Supplementary_Figure_11.csv) contain the corresponding numerical results. The biological analysis guides describe how each measurement is processed. [Four-state and cellular analyses](analysis/occupancy.md) · [Microarray and sequence-opportunity analyses](analysis/transfer.md)
