# Download and prepare study data

Run these commands from the `reproduction/` directory. Each distributed file is at most 100,000,000 bytes. Larger public inputs are retrieved into a cache you choose. The large derived CAP tensor can be rebuilt offline from sequence and site records. Use the archive checksum verification before starting. [Reproduction guide](../README.md)

| Resource | Transfer or local size | Recipe | Verification |
|---|---:|---|---|
| Native UCSC hg19.2bit | 816,241,703 bytes | Fetch `hg19`, extract 401-base windows | UCSC MD5 and 71,825 sequence windows |
| Native UCSC hg38.2bit | 835,393,456 bytes | Fetch `hg38`, extract the independent cohort | UCSC MD5 and 3,890 candidate windows before ambiguous-base filtering |
| CAP stress input paired.pt | 123,436,905 bytes | Rebuild offline from 8,960 annotated sequences | Every element of all 13 tensors via dtype, shape and per-tensor SHA-256 |
| GSE85122 four-state reads | 52 FASTQ files, 470,524,976 bytes in total | Fetch all or selected runs and recount the predeclared inserts | Record counts and all 16,848 run-by-insert counts |
| Additional GSE85122 POU comparisons | 96 FASTQ files, 1,431,796,419 bytes in total | Fetch `coop-additional` and recount the additional panel | ENA FASTQ sizes and MD5s, run read totals and 31,104 run-by-insert counts |
| CAP model cohorts | 70 source FASTQ accessions | Optional raw download or held-out sequence check | Per-run bytes and MD5, plus 5,888 exact held-out reads across 37 runs |
| GSE171734 gcPBM | 74,716,190 bytes | Fetch Zenodo archive and align the four reported chamber tables | Archive MD5/SHA-256 and the per-member hashes in the ledger |

The downloader streams to a temporary file and checks the expected byte count and MD5 before replacing a destination. A matching cached file is reused. The large genome downloads use byte ranges and two public hosts. Running the same command after interruption is safe. Each CPU/biology environment needs `requests` for download and the dependencies listed in the reproduction guide for the processing scripts.

## Download by assembly or accession

```sh
python data_prep/fetch.py --list
python data_prep/fetch.py hg38 --dest ../raw-cache
python data_prep/clean_genome.py hg38 ../raw-cache/hg38.2bit --out ../raw-cache/hg38_windows.csv.gz
python data_prep/fetch.py hg19 --dest ../raw-cache
python data_prep/clean_genome.py hg19 ../raw-cache/hg19.2bit --out ../raw-cache/hg19_windows.csv.gz
```

The cleaner reads the frozen centres in the corresponding assembly, extracts zero-based half-open intervals [mid−200, mid+201), and checks every string against the deposited window. The independent hg38 analysis subsequently drops 18 windows with ambiguous bases. The output columns are `chrom,mid,seq`. To reconstruct the centres from the peak files as well, use `analysis/chip_transport.py --genome PATH` and `analysis/geometry.py --genome PATH` inside a disposable working copy. The download manifests identify each peak file. [UCSC hg19](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/) · [UCSC hg38](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/)

## Rebuild the optional CAP tensor

Use the model environment from the reproduction guide.

```sh
python data_prep/rebuild_cap.py
```

`cap_layout.csv.gz` contains the observed read orientation, motif coordinates, geometry, run accession and available FASTQ record index. The sequence encoder combines the measured 40 bases with 28 padding positions on each side, regenerates the two five-offset anchor tensors and the unmasked interface and computes geometry features. `cap_taxonomy.csv` maps the physically ordered factors to the frozen embedding indices. The compact metadata is joined to the separately supplied cohort by row ID and canonical sequence. The output is `data/binding/prediction_inputs/paired.pt`. Use `--output PATH` to rebuild elsewhere. Tensor hashes use contiguous, little-endian numeric elements, so PyTorch container serialization details do not affect validation.

```sh
python data_prep/fetch.py cap-held --dest ../raw-cache
python data_prep/check_cap_reads.py --fastq-dir ../raw-cache
```

The held-out cleaner checks every selected physical read against its record index, original orientation, length, alphabet and per-base Q30 requirement. For a single run add `--run ERR13421065` and fetch just that accession. Development sequences came from processed sequence lists. Their public source run and the frozen sequences/site annotations are provided. Direct FASTQ record indices apply to the held-out rows. All 8,960 rows are checked at tensor rebuild. Use `cap-all` for all 70 public source runs. [CAP run manifest](cap_sources.csv) · [ENA CAP-SELEX](https://www.ebi.ac.uk/ena/browser/view/PRJEB66722)

## Recount the four molecular states

```sh
python data_prep/fetch.py SRR4297857 --dest ../raw-cache
python data_prep/clean_coop.py --fastq-dir ../raw-cache --run SRR4297857 --out ../raw-cache/example_counts.csv
python data_prep/fetch.py coop-all --dest ../raw-cache
python data_prep/clean_coop.py --fastq-dir ../raw-cache --out ../raw-cache/sox_counts.csv.gz
```

The standard download is the ENA single-end FASTQ. If the ENA endpoint fails, the downloader tries a checksummed NCBI SRA mirror where one is recorded. To select the archive directly, add `--format sra` to the fetch command. SRA cleaning uses `fastq-dump` from NCBI SRA Toolkit (tested with 3.4.1). Install it on PATH or supply the executable with `--sra-tool`. Conversion writes to a temporary directory and removes the converted copy after counting. Existing FASTQ files can be read without SRA Toolkit. `--format fastq` restricts fetching to the FASTQ representation. `--list --format sra` lists the mirrored accessions. [ENA file reports](https://ena-docs.readthedocs.io/en/latest/retrieval/programmatic-access/file-reports.html) · [NCBI SRA Toolkit](https://github.com/ncbi/sra-tools)

The cleaner uses the published 324-insert design. For the 40 runs marked `unique_template`, exactly one full-flank match to a design insert must occur in the read. The 12 runs marked `first_flanks` use the first full left-flank position, exact complete flanks and the design insert. Each run must recover its recorded number of reads and each of the 324 expected counts. The full run produces 4,212 rows with U, S, P and D. A single-state run leaves the other states blank. Use a complete four-state table with `helixpair four-state`. [Run download manifest](coop_sources.csv) · [Run-to-reaction assignments](../data/occupancy/inputs/sox_runs.csv) · [GSE85122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE85122)

For the six additional protein conditions in Supplementary Note 24, the run manifest records the ENA-generated FASTQ URL, byte count and MD5 separately from the submitted-file metadata. The download group `coop-additional` covers these 96 runs. The original `coop-all` group covers the 52 Fig. 8 runs. [Additional run manifest](../data/occupancy/inputs/gse85122_additional_runs.csv) · [ENA project PRJNA336263](https://www.ebi.ac.uk/ena/browser/view/PRJNA336263)

```sh
python data_prep/fetch.py SRR4297832 --dest ../raw-cache
python data_prep/clean_coop.py --panel additional --run SRR4297832 --fastq-dir ../raw-cache --out ../raw-cache/example_additional.csv
python data_prep/fetch.py coop-additional --dest ../raw-cache
python data_prep/clean_coop.py --panel additional --fastq-dir ../raw-cache --out ../raw-cache/additional_counts.csv.gz
```

## Rebuild the microarray inputs

```sh
python data_prep/fetch.py gcpbm --dest ../raw-cache
python analysis/acquire_data.py gc --zenodo ../raw-cache/Cooperative-gcPBM-1.0.0.zip
```

Run the second command in a working copy because it rewrites `data/transfer/inputs`. It joins the four chamber tables by probe, orientation, replicate and sequence, checks matching spot keys and extracts the alignment data. The result has 71,960 spot rows. Existing acquisition commands for the peak maps and the accession example are linked in the occupancy and transfer analysis guides. [Zenodo source](https://doi.org/10.5281/zenodo.8209036) · [Fig. 8 inputs](../analysis/occupancy.md) · [Supplementary Fig. 11 inputs](../analysis/transfer.md)
