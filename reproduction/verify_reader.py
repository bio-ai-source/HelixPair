"""Check the installed reader software against the publication's stored measurements."""
from collections import Counter
import csv
import gzip
from importlib.resources import files
import json
import math
from pathlib import Path
import tempfile

from helixpair_reader import __version__
from helixpair_reader.bank import audit
from helixpair_reader.counts import state_rows
from helixpair_reader.panel import evaluate
from helixpair_reader.profile import profile

ROOT = Path(__file__).resolve().parent
S6 = ROOT / "data/binding"


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_bank():
    rows = []
    for r in read(ROOT / "data/atlas_inputs/fits.csv"):
        c = float(r["C_overall"]) - 3.29 * float(r["se_overall"])
        for tag in ("centre", "v1", "v2"):
            centre = tag == "centre"
            delta = "x_Delta_centre" if centre else f"x_Delta_dual_{tag}_z0.01"
            row = dict(pair=r["pair"], reference=tag, count_threshold=c, contrast=float(r[delta]))
            for side, symbol in (("left", "A"), ("right", "B")):
                for gate, col in (("kl", "cdrop"), ("bce", "dloss")):
                    row[f"{gate}_{side}"] = 0 if centre else float(r[f"x_{tag}_{col}_{symbol}_z0.01"])
            rows.append(row)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bank.csv"
        with path.open("w", newline="") as dest:
            w = csv.DictWriter(dest, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        calls = audit(path)
    published = {r["pair"]: r for r in read(S6/"atlas_decisions.csv")
                 if r["analysis"] == "exact functional, Monte Carlo estimate"}
    labels = {"training-gated reference reaches threshold": "estimated_witness",
              "unresolved": "unresolved", "below count-support threshold": "below_count_support"}
    require({c["pair"] for c in calls} == set(published), "Atlas coverage mismatch")
    for c in calls:
        r = published[c["pair"]]
        require(c["status"] == labels[r["decision"]] and c["full_class_upper"] is None, c["pair"])
        require(math.isclose(c["max_feasible"], float(r["training_feasible_max_estimate"]), abs_tol=1e-9), c["pair"])
    return dict(Counter(c["status"] for c in calls))


def verify():
    bank = verify_bank()
    published = [r for r in read(S6/"accession_profile.csv") if r["study"] == "ERR943321"]
    motifs = list(dict.fromkeys(r["orientation"] for r in published))
    prof = profile(S6/"example/ERR943321.fastq.gz", motifs, 40, 24, 0)
    actual = {(r["orientation"], r["gap"]): (r["count"], r["positions"]) for r in prof}
    expected = {(r["orientation"], int(r["gap"])): (int(r["count"]), int(r["positions"])) for r in published}
    require(actual == expected, "Accession profile mismatch")
    states = state_rows(ROOT/"data/occupancy/inputs/sox_counts.csv.gz", minimum=0)
    for r in states:
        precise = math.log(((r["D"]+0.5)*(r["U"]+0.5))/((r["S"]+0.5)*(r["P"]+0.5)))
        require(abs(r["interaction"]-precise) < 1e-12, str(r["insert"]))
    design = json.loads(files("helixpair_reader").joinpath("examples/panel.json").read_text())
    statuses = []
    for k, outcome in [(170, "feasible_witness"), (172, "unresolved"), (180, "independent_excluded")]:
        result = evaluate(dict(design, target_count=k, background_count=300-k))
        require(result["status"] == outcome, outcome)
        statuses.append(outcome)
    return dict(reader_version=__version__, empirical_decisions=bank, finite_decisions=statuses,
                verified_profile_cells=len(actual), eligible_reads=prof[0]["eligible_reads"],
                total_reads=prof[0]["records"], matched_four_state_rows=len(states))


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
