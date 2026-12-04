# HelixPair

HelixPair helps you interpret enrichment measurements for pairs of transcription factors. You can look up an ordered human TF pair, count motif pairs in your own reads, ask whether single-factor binding can explain an observed contrast, or separate single-factor and interaction effects in a four-state assay. The `helixpair` command runs on CPU.

[中文使用指南](docs/usage.zh-CN.md) · [Input formats and interpretation](docs/usage.md) · [Reproduce the paper](reproduction/README.md)

## Install and run a first example

Use Python 3.11 or later. From the repository root, run `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run

```sh
python -m pip install .
helixpair --version
helixpair examples my-example
helixpair panel my-example/panel.json
```

If you downloaded the reader wheel, run `python -m pip install ./helixpair_reader-1.0.1-py3-none-any.whl` in its directory. The same `helixpair examples`, `panel`, `bank`, `four-state` and `atlas` commands work there. The input guide includes a two-read FASTQ for `profile`. [FASTQ example](docs/usage.md#count-configurations-in-your-own-fastq)

The version output is `1.0.1`. In the example, `status` is `independent_excluded`. The lower confirmation contrast (`lower_count`, 0.16893) exceeds the independent-binding upper bound (`upper_reference`, 0.07846). Both are in natural-log units. The conclusion applies to the independent class and joint inputs specified in this finite design. You can also run the commands with `python -m helixpair_reader`. Use `helixpair panel --help` for the options of a command.

The same panel illustrates where the data give a different answer. Change only `target_count` and `background_count` in a copy of the JSON. Counts of 170 and 130 yield `feasible_witness`. Counts of 172 and 128 yield `unresolved`. Use `--out result.json` to save any panel result.

## Choose a command for your data

| You have | Command | Read the result |
|---|---|---|
| An ordered pair from the human binding atlas | `atlas TF1 TF2` | Look at the selected gap, count support and whether a feasible reference reached the threshold. The atlas includes 980 ordered labels. |
| A trimmed, fixed-length FASTQ or FASTQ.gz | `profile` | Check eligible reads, counts and available positions at each gap. Use the same filtering for selected and input libraries. |
| Fitted single-factor references and a count threshold | `bank` | Check the best feasible reference, its losses on both factors and the largest examined contrast. Untested references can still change an empirical decision. |
| A finite panel with known joint inputs | `panel` | Compare the independent confirmation limit, feasible witness and full-class upper bound. Supply both joint input distributions and use separate confirmation counts. |
| U, S, P and D counts for each insert and reaction | `four-state` | Compare changes relative to a matched reference within each replicate. Read `delta_total`, `delta_monomers` and `delta_interaction` together. |

Run the other examples from the repository root after creating `my-example`.

```sh
helixpair atlas POU4F1 ERG
helixpair bank my-example/references.csv --out my-example/bank.csv
helixpair four-state my-example/four_state.csv --reference CGCATTGTTAATGCTAATAGA --out my-example/effects.csv
helixpair profile reproduction/data/binding/example/ERR943321.fastq.gz --length 40 --max-gap 24 --motif TATGCA.ACCGGA --motif ACCGGA.TATGCA --motif TGCATA.ACCGGA --motif TATGCA.TCCGGT --out my-example/profile.csv
```

For POU4F1–ERG the atlas reports gap 0 and a training-feasible reference estimate of 2.12489 against a threshold of 0.58427. The bank example returns one estimated witness and one unresolved pair. The four-state example returns four rows across two reaction repeats. The FASTQ example yields 77,768 eligible reads out of 77,771, with 24 motif-pair occurrences across 100 orientation/gap cells. The full guide describes each input column and explains how to interpret a missing bound. [Guide for your own measurements](docs/usage.md)

## Verify the installation or reproduce the study

```sh
python -m unittest discover -s tests -v
python reproduction/verify_reader.py
```

The second command compares the installed reader with 213 fitted atlas decisions, 100 public-accession profile cells and 4,212 four-state observations. For the study analyses, five CPU workflows regenerate the atlas comparisons, reference-sensitivity figures, finite-panel simulations, molecular and cellular results, and Sox2–POU partner comparisons. A sixth workflow trains the reduced-budget CAP models and repeats the Coop-seq comparison. [Study environments and commands](reproduction/README.md) · [Download and clean larger data](reproduction/data_prep/README.md)

## System and run times

On 64-bit Windows 11 (build 26200), Python 3.11.14, Intel Core i9-13900H and 64 GB RAM, installation into a fresh environment took 22 seconds with the package cache available. The example panel took about 1 second including command startup (median of three runs). Reader commands use CPU. The separate paper model benchmark used PyTorch with CUDA. [Measured example and workflow times](docs/validation.md)

## License and citation

The original HelixPair software is distributed under the MIT License. Third-party software, matrices, measurements and deposited datasets retain their source terms. The data guide and analysis ledgers identify the source accessions and studies. Cite the software version and the original datasets used in your analysis. [Software license](LICENSE) · [Software citation](CITATION.cff) · [Data sources](reproduction/data_prep/README.md)
