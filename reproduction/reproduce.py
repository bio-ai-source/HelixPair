"""Run a paper workflow in its own copy of verified release files."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ATLAS_COMPARISON = [
    "data/binding/atlas_reference_comparison.csv",
    "data/binding/atlas_reference_comparison_pairs.csv",
    "data/binding/external_rank_check.csv",
]
WORKFLOWS = {
    "pou-partners": ["analysis/pou_partners.py"],
    "quick": ["analysis/accession_example.py", "analysis/atlas_audit.py", "analysis/atlas_reference_comparison.py", "analysis/external_rank_check.py",
              "analysis/check_atlas_sources.py", "analysis/reproduce_theory_summaries.py"],
    "decision": ["analysis/atlas_audit.py", "analysis/atlas_reference_comparison.py", "analysis/external_rank_check.py",
                 "analysis/panel_experiment.py", "analysis/decision_yield.py",
                 "analysis/figures.py"],
    "biology": ["analysis/sox_tests.py", "analysis/chip_transport.py", "analysis/atlas_coverage.py",
                "analysis/figure_data.py", "analysis/figure8.py", "analysis/check_evidence.py",
                "analysis/gcpbm.py", "analysis/calibrate.py", "analysis/geometry.py",
                "analysis/opportunity.py", "analysis/figure.py", "analysis/verify.py"],
    "models": ["data_prep/rebuild_cap.py", "analysis/cap_stress.py", "analysis/coop_compare.py"],
    "figures": ["analysis/replot_main.py", "analysis/check_illustrations.py"],
}
TABLES = {
    "pou-partners": ["Source_Data_Supplementary_Table_52.csv"],
    "quick": ["data/binding/accession_profile.csv", "data/binding/atlas_decisions.csv", *ATLAS_COMPARISON],
    "decision": ["data/binding/finite_trials.csv.gz", "data/binding/finite_fixed_slots.csv",
                 "data/binding/atlas_decisions.csv", *ATLAS_COMPARISON, "Source_Data_Figure_6.csv"],
    "biology": ["Source_Data_Figure_8.csv", "Source_Data_Supplementary_Figure_11.csv"],
    "models": ["data/binding/cap_disjoint.csv", "data/binding/coop_comparison.csv"],
    "figures": ["data/figure_panels/panel_values.csv"],
}


def run(group, work):
    work.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=group + "-", dir=work.resolve()))
    print("Working copy and logs:", dest, flush=True)
    manifest = ROOT / "SHA256SUMS.txt"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        src, target = (ROOT / name).resolve(), (dest / name).resolve()
        if ROOT not in src.parents or dest not in target.parents:
            raise ValueError("Invalid manifest path: " + name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Checksum mismatch: " + name)
    shutil.copyfile(manifest, dest / manifest.name)
    # Require fresh generation of the numerical tables in this new working copy.
    for name in TABLES[group]:
        (dest / name).unlink()
    versions = {}
    for name in ("numpy", "scipy", "pandas", "matplotlib", "torch"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    report = dict(workflow=group, python=platform.python_version(), platform=platform.platform(),
                  versions=versions, status="running", steps=[])
    record = dest / "replay_report.json"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", PYTHONUTF8="1")
    for index, script in enumerate(WORKFLOWS[group], 1):
        log = dest / f"step-{index:02d}.log"
        print(f"[{index}/{len(WORKFLOWS[group])}] {script}", flush=True)
        with log.open("wb") as stream:
            proc = subprocess.run([sys.executable, "-B", str(dest / script)], cwd=dest, env=env,
                                  stdout=stream, stderr=subprocess.STDOUT)
        report["steps"].append(dict(script=script, log=log.name, exit_code=proc.returncode))
        if proc.returncode:
            report["status"] = "failed"
        record.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if proc.returncode:
            print(log.read_text(encoding="utf-8", errors="replace")[-2400:], file=sys.stderr)
            return proc.returncode
    import pandas as pd
    report["verified_tables"] = {}
    try:
        for name in TABLES[group]:
            original, regenerated = pd.read_csv(ROOT / name), pd.read_csv(dest / name)
            pd.testing.assert_frame_equal(original, regenerated, rtol=1e-6, atol=1e-7)
            report["verified_tables"][name] = len(regenerated)
    except (OSError, ValueError, AssertionError) as error:
        report.update(status="output_mismatch", detail=str(error))
        record.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Reproduced table comparison failed. Inspect {record}", file=sys.stderr)
        return 1
    report["status"] = "complete"
    record.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Completed:", record)
    return 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("workflow", choices=WORKFLOWS)
    cli.add_argument("--work", type=Path, required=True, help="Parent directory for a fresh, independently rerunnable working copy")
    args = cli.parse_args()
    raise SystemExit(run(args.workflow, args.work))
