# Software checks and example run times

## Reader software

On 64-bit Windows 11 (build 26200), Python 3.11.14 and an Intel Core i9-13900H with 64 GB RAM, installing the reader in a fresh virtual environment with the package cache available took 22 seconds. NumPy 2.4.6 and SciPy 1.17.1 were installed. The finite panel took 1.0 s (median of three calls including startup) and returned `independent_excluded`, with a lower confirmation contrast of 0.16893 and an upper independent-binding bound of 0.07846. Counting the example FASTQ took 1.4 s, yielding 77,768 eligible reads and 24 motif-pair occurrences over 100 cells.

To check your installation, run the following commands from the repository root. The six unit tests exercise the reader commands. The verification compares 213 fitted atlas decisions, 100 FASTQ profile cells and 4,212 four-state observations against the corresponding study data.

```sh
python -m unittest discover -s tests -v
python reproduction/verify_reader.py
```

## Study analyses

Five CPU workflows were checked on the distributed study inputs. The verification record identifies the scripts, comparison tables, row counts and software versions for each run. It also records the separate reduced-budget training benchmark, which regenerated 138 CAP model-by-pair rows and 48 Coop-seq rows using PyTorch 2.11.0+cu128 on an NVIDIA GeForce RTX 4090 Laptop GPU. The training benchmark took 191 s on that device. [Verification record](../reproduction/SOFTWARE_VALIDATION.json) · [Workflow inputs and commands](../reproduction/README.md)
