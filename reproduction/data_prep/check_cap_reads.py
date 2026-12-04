"""Verify the held-out sequenced inserts in the compact CAP layout against ENA run records."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
from sra_reads import fastq_for

HERE = Path(__file__).resolve().parent


def check(directory, selected=None, sra_tool=None):
    by_run = defaultdict(dict)
    with gzip.open(HERE / "cap_layout.csv.gz", "rt", newline="") as src:
        for r in csv.DictReader(src):
            if r["record_index"]:
                run = r["run_accession"]
                i = int(float(r["record_index"]))
                if i in by_run[run] and by_run[run][i] != r["raw40"]:
                    raise ValueError(f"Inconsistent indexed sequence at {run}, {i}")
                by_run[run][i] = r["raw40"]
    runs = sorted(by_run) if not selected else sorted(set(selected))
    if set(runs) - by_run.keys():
        raise ValueError("Selected run has no held-out record indices in this layout")
    total = 0
    for run in runs:
        wanted = by_run[run]
        seen = 0
        with fastq_for(run, [directory], sra_tool) as path, (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="ascii") as src:
            for i, header in enumerate(src):
                sequence = src.readline().rstrip("\r\n")
                plus = src.readline()
                qualities = src.readline().rstrip("\r\n")
                if not header.startswith("@") or not plus.startswith("+") or len(sequence) != len(qualities):
                    raise ValueError(f"Invalid FASTQ record {run}:{i}")
                if i in wanted:
                    if (sequence != wanted[i] or len(sequence) != 40 or set(sequence) - set("ACGT")
                            or min(map(ord, qualities)) - 33 < 30):
                        raise ValueError(f"Read or quality mismatch at {run}:{i}")
                    seen += 1
                    if seen == len(wanted):
                        break
        if seen != len(wanted):
            raise ValueError(f"Missing held-out rows for {run}")
        total += seen
    print(f"Verified {total:,} selected physical reads across {len(runs)} run(s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastq-dir", required=True, type=Path)
    parser.add_argument("--run", action="append", help="Limit to a specific held-out accession (repeatable)")
    parser.add_argument("--sra-tool", help="Path to NCBI fastq-dump if using a .sra archive")
    args = parser.parse_args()
    check(args.fastq_dir, args.run, args.sra_tool)
