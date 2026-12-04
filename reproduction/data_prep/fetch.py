"""Download versioned public inputs into a user-selected cache and verify publisher digests."""
import argparse
import csv
import gzip
import hashlib
import os
from pathlib import Path
import tempfile
import time

import requests

HERE = Path(__file__).resolve().parent
LIMIT = 100_000_000
BLOCK = 16 * 1024 * 1024
RUN_CATALOGS = {
    "cap-all": (HERE / "cap_sources.csv", "run_accession", "fastq_bytes", "fastq_md5", "url"),
    "coop-all": (HERE / "coop_sources.csv", "run", "bytes", "md5", "url"),
    "coop-additional": (HERE.parent / "data/occupancy/inputs/gse85122_additional_runs.csv",
                        "run", "ena_fastq_bytes", "ena_fastq_md5", "ena_fastq_url"),
}


def catalog(sra=False):
    assets = {}
    for build, size, checksum in (("hg19", 816241703, "bcdbfbe9da62f19bee88b74dabef8cd3"),
                                  ("hg38", 835393456, "dcc3ea27079aa6dc3f9deccd7275e0f8")):
        key = f"goldenPath/{build}/bigZips/{build}.2bit"
        assets[build] = (build + ".2bit", size, checksum, ["https://genome-browser.s3.amazonaws.com/" + key,
                                                           "https://hgdownload.soe.ucsc.edu/" + key])
    assets["gcpbm"] = ("Cooperative-gcPBM-1.0.0.zip", 74716190, "0f9cd1cfd693ff005116545adac869dc",
                        ["https://zenodo.org/api/records/8209036/files/Cooperative-gcPBM-1.0.0.zip/content",
                         "https://zenodo.org/records/8209036/files/Cooperative-gcPBM-1.0.0.zip?download=1"])
    for path, run_col, size_col, md5_col, url_col in RUN_CATALOGS.values():
        with path.open(encoding="utf-8", newline="") as src:
            for row in csv.DictReader(src):
                key = row[run_col]
                if sra:
                    if row.get("sra_url"):
                        assets[key] = (key + ".sra", int(row["sra_bytes"]), row["sra_md5"], [row["sra_url"]])
                else:
                    assets[key] = (key + ".fastq.gz", int(row[size_col]), row[md5_col], [row[url_col]])
    return assets


def matches(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest() == expected


def write_file(url, size, out):
    ranged = size > LIMIT
    start = 0
    while start < size:
        end = min(start + BLOCK, size) - 1 if ranged else size - 1
        headers = {"Accept-Encoding": "identity"}
        request_url = url
        if ranged:
            headers["Range"] = f"bytes={start}-{end}"
            request_url += ("&" if "?" in url else "?") + f"span={start}-{end}"
        for attempt in range(3):
            out.seek(start)
            out.truncate()
            try:
                with requests.get(request_url, headers=headers, stream=True, timeout=(12, 90)) as resp:
                    resp.raise_for_status()
                    if resp.status_code == 206:
                        if resp.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                            raise ValueError("Unexpected Content-Range for " + url)
                        expect = end - start + 1
                    elif resp.status_code == 200 and start == 0:
                        expect = size
                    else:
                        raise ValueError(f"Unexpected HTTP response {resp.status_code} for {url}")
                    for chunk in resp.iter_content(1024 * 1024):
                        if out.tell() - start + len(chunk) > expect:
                            raise ValueError("Remote file exceeds pinned byte count")
                        out.write(chunk)
                    if out.tell() != start + expect:
                        raise ValueError(f"Incomplete download at byte {out.tell()}")
                start = out.tell()
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)


def fetch(item, destination):
    name, size, expected, urls = item
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / name
    if matches(path, size, expected):
        print("Verified cached", name, size, flush=True)
        return path
    with tempfile.NamedTemporaryFile(dir=destination, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        errors = []
        for url in urls:
            try:
                with stage.open("w+b") as out:
                    write_file(url, size, out)
                if not matches(stage, size, expected):
                    raise ValueError("Publisher MD5 mismatch")
                os.replace(stage, path)
                print("Downloaded and verified", name, size, expected, flush=True)
                return path
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"{url}: {exc}")
        raise RuntimeError("Download failed. " + " | ".join(errors))
    finally:
        stage.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", nargs="*", help="hg19, hg38, gcpbm, an SRR/ERR accession, or a run group")
    parser.add_argument("--list", action="store_true", help="Print accession, exact size, checksum and source")
    parser.add_argument("--format", choices=("auto", "fastq", "sra"), default="auto",
                        help="For sequencing runs, auto uses the ENA FASTQ with an NCBI SRA fallback")
    parser.add_argument("--dest", type=Path, default=Path("raw-cache"))
    args = parser.parse_args()
    assets = catalog(sra=args.format == "sra")
    alternate = catalog(sra=True) if args.format == "auto" else {}
    if args.list:
        for key, (name, size, checksum, urls) in assets.items():
            print(key, size, checksum, urls[0], sep="\t")
    elif not args.asset:
        parser.error("Select an asset or use --list")
    else:
        selected = []
        for key in args.asset:
            if key in RUN_CATALOGS or key == "cap-held":
                if key == "cap-held":
                    with gzip.open(HERE / "cap_layout.csv.gz", "rt", newline="") as stream:
                        group = sorted({r["run_accession"] for r in csv.DictReader(stream) if r["record_index"]})
                else:
                    manifest, run_col, *_ = RUN_CATALOGS[key]
                    with manifest.open(encoding="utf-8", newline="") as stream:
                        group = [row[run_col] for row in csv.DictReader(stream)]
                missing = sorted(set(group) - assets.keys())
                if missing:
                    parser.error(f"No pinned {args.format} file for {', '.join(missing)}; use --format auto")
                selected.extend(group)
            elif key in assets:
                selected.append(key)
            else:
                parser.error(f"Unknown asset {key!r}. Run --list")
        for key in dict.fromkeys(selected):
            backup = alternate.get(key) if key.startswith(("SRR", "ERR")) else None
            if backup and matches(args.dest / backup[0], backup[1], backup[2]):
                print("Verified cached", backup[0], flush=True)
                continue
            try:
                fetch(assets[key], args.dest)
            except RuntimeError:
                if backup is None:
                    raise
                print("Switching to the NCBI SRA archive for", key, flush=True)
                fetch(backup, args.dest)
