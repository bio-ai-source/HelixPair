"""Extract the paper's 401-base windows from the native UCSC twoBit and verify each sequence."""
import argparse
import csv
import gzip
import hashlib
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "analysis"))
from chip_transport import Reference

ASSEMBLIES = {
    "hg19": ("bcdbfbe9da62f19bee88b74dabef8cd3", ROOT / "data/occupancy/inputs/hg19_windows.csv.gz"),
    "hg38": ("dcc3ea27079aa6dc3f9deccd7275e0f8", ROOT / "data/transfer/inputs/held_hg38_windows.csv.gz"),
}


def clean(assembly, genome, output):
    md5, coordinates = ASSEMBLIES[assembly]
    if output.resolve() in (genome.resolve(), coordinates.resolve()):
        raise ValueError("Use a new destination for the cleaned windows")
    with genome.open("rb") as source:
        if hashlib.file_digest(source, "md5").hexdigest() != md5:
            raise ValueError(f"Expected the native UCSC {assembly}.2bit")
    ref = Reference(genome)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    n = 0
    try:
        with gzip.open(coordinates, "rt", newline="") as src, gzip.open(stage, "wt", newline="") as dst:
            writer = csv.writer(dst, lineterminator="\n")
            writer.writerow(("chrom", "mid", "seq"))
            for row in csv.DictReader(src):
                mid = int(row["mid"])
                seq = ref.sequence(row["chrom"], mid-200, mid+201)
                if seq != row["seq"]:
                    raise ValueError(f"Sequence mismatch at {assembly} {row['chrom']}:{mid}")
                writer.writerow((row["chrom"], mid, seq))
                n += 1
        os.replace(stage, output)
    finally:
        ref.f.close()
        stage.unlink(missing_ok=True)
    print(f"{assembly}: verified all {n:,} windows; {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembly", choices=ASSEMBLIES)
    parser.add_argument("genome", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Output CSV.gz")
    args = parser.parse_args()
    clean(args.assembly, args.genome, args.out)
