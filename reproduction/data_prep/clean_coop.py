"""Recount GSE85122 runs and verify every physical insert against the deposited counts."""
import argparse
from collections import Counter
import csv
import gzip
import json
import os
from pathlib import Path
import re
import tempfile
from sra_reads import fastq_for

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "data/occupancy" / "inputs"
LEFT = b"GAGTCGTCTCGTCAGCAC"
RIGHT = b"CCGTAGAGCACTCAGGTC"
UNIQUE = re.compile(b"(?=" + LEFT + b"([ACGT]{21})" + RIGHT + b")")
FIRST = re.compile(LEFT + b"([ACGT]*?)" + RIGHT)
STATES = ("D", "P", "S", "U")


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def count_run(source, policy, design):
    counts, records = Counter(), 0
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rb") as stream:
        for header in stream:
            seq = stream.readline().rstrip(b"\r\n")
            plus = stream.readline()
            qual = stream.readline().rstrip(b"\r\n")
            if not header.startswith(b"@") or not plus.startswith(b"+") or not seq or len(seq) != len(qual):
                raise ValueError(f"Malformed FASTQ record {records+1} in {source}")
            records += 1
            if policy == "first_flanks":
                pos = seq.find(LEFT)
                hit = FIRST.match(seq, pos) if pos >= 0 else None
                if hit and hit[1] in design:
                    counts[hit[1]] += 1
            else:
                hits = [m[1] for m in UNIQUE.finditer(seq) if m[1] in design]
                if len(hits) == 1:
                    counts[hits[0]] += 1
    return counts, records


def clean(directories, output, runs=None, sra_tool=None, panel="original"):
    design = {r["insert"].encode() for r in read_csv(INPUT / "sox_design.csv")}
    if panel == "additional":
        counts_name = "gse85122_additional_counts.csv.gz"
        mapping = read_csv(INPUT / "gse85122_additional_runs.csv")
        sources = {r["run"]: r for r in mapping}
    else:
        counts_name = "sox_counts.csv.gz"
        mapping = read_csv(INPUT / "sox_runs.csv")
        sources = {r["run"]: r for r in read_csv(HERE / "coop_sources.csv")}
    deposited = {(INPUT / name).resolve() for name in ("sox_counts.csv.gz", "gse85122_additional_counts.csv.gz")}
    if output.resolve() in deposited or any(
            output.resolve() == (d / (run + suffix)).resolve()
            for d in directories for run in sources for suffix in (".fastq.gz", ".fastq", ".sra")):
        raise ValueError("Choose an output file distinct from deposited counts and raw reads")
    if runs and set(runs) - sources.keys():
        raise ValueError("Unknown run(s): " + ", ".join(sorted(set(runs) - sources.keys())))
    reference = {(r["pair"], r["rep"], r["insert"]): r for r in read_csv(INPUT / counts_name)}
    result = {}
    total_records = total_runs = 0
    for row in mapping:
        run = row["run"]
        if runs and run not in runs:
            continue
        with fastq_for(run, directories, sra_tool) as path:
            counts, n = count_run(path, sources[run]["rule"], design)
        if n != int(sources[run]["records"]):
            raise ValueError(f"Record count differs for {run}: {n}")
        total_records += n
        total_runs += 1
        for insert in design:
            key = row["pair"], row["rep"], insert.decode()
            value = counts[insert]
            if value != int(reference[key][row["state"]]):
                raise ValueError(f"Count differs for {run} / {insert.decode()}")
            result.setdefault(key, {})[row["state"]] = value
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        opener = gzip.open if output.suffix == ".gz" else open
        with opener(stage, "wt", encoding="utf-8", newline="") as dest:
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow(("pair", "rep", "insert", *STATES))
            for key, values in sorted(result.items()):
                writer.writerow((*key, *(values.get(s, "") for s in STATES)))
        os.replace(stage, output)
    finally:
        stage.unlink(missing_ok=True)
    print(json.dumps(dict(runs=total_runs, reads=total_records, verified_counts=total_runs*len(design), output=str(output))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastq-dir", type=Path, required=True, action="append", help="Repeat for multiple input directories")
    parser.add_argument("--run", action="append", help="Limit to one or more accession(s); absent state columns remain empty")
    parser.add_argument("--sra-tool", help="Path to NCBI fastq-dump if using a .sra archive")
    parser.add_argument("--out", type=Path, required=True, help="CSV or CSV.gz output")
    parser.add_argument("--panel", choices=["original", "additional"], default="original",
                        help="Use the Fig. 8 manifest or the six additional GSE85122 conditions")
    args = parser.parse_args()
    clean(args.fastq_dir, args.out, args.run, args.sra_tool, args.panel)
