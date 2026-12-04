"""Read the public FASTQ or convert a downloaded SRA with the NCBI SRA Toolkit."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import tempfile


@contextmanager
def fastq_for(run, directories, tool=None):
    paths = [p / (run + suffix) for p in directories for suffix in (".fastq.gz", ".fastq")]
    for path in paths:
        if path.is_file():
            yield path
            return
    archives = [root / (run + ".sra") for directory in directories
                for root in (directory, directory / run)]
    sra = next((path for path in archives if path.is_file()), None)
    if not sra:
        raise FileNotFoundError(
            f"Missing reads for {run}. Use python data_prep/fetch.py --list to check its catalog, "
            f"or download the accession with prefetch {run} -O CACHE/{run}."
        )
    executable = tool or shutil.which("fastq-dump")
    if not executable:
        raise FileNotFoundError("Converting an .sra requires NCBI fastq-dump on PATH or --sra-tool /path/to/fastq-dump")
    with tempfile.TemporaryDirectory(prefix="helixpair-reads-") as t:
        subprocess.run([str(executable), "--gzip", "--outdir", t, str(sra.resolve())], check=True)
        output = Path(t) / (run + ".fastq.gz")
        if not output.is_file():
            raise FileNotFoundError("fastq-dump produced no single-end FASTQ for " + run)
        yield output
