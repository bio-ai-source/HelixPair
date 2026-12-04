"""Command line interface for the public HelixPair reader tools."""
import argparse
import csv
from contextlib import contextmanager
from importlib.resources import files
import json
import os
from pathlib import Path
import sys
import tempfile

from . import __version__
from .bank import audit
from .counts import state_rows
from .panel import evaluate
from .profile import profile

EXAMPLES = files("helixpair_reader").joinpath("examples")
TEMPLATES = ("panel.json", "four_state.csv", "references.csv")


@contextmanager
def output_file(path):
    if path is None:
        yield sys.stdout
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def lookup(left, right):
    target = (left.casefold(), right.casefold())
    with EXAMPLES.joinpath("atlas_decisions.csv").open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        if (row["tf1"].casefold(), row["tf2"].casefold()) == target:
            fields = ("pair", "tf1", "tf2", "analysis", "decision", "d_star", "r_star", "kmers",
                      "threshold_exact", "training_feasible_max_estimate", "examined_margin",
                      "passed_examined", "mc_targets_met", "witness_also_passes_held_gates",
                      "full_class_upper", "upper_status")
            result = {k: row[k] or None for k in fields}
            for k in ("d_star", "r_star"):
                result[k] = int(float(result[k])) if result[k] is not None else None
            for k in ("threshold_exact", "training_feasible_max_estimate", "examined_margin", "full_class_upper"):
                result[k] = float(result[k]) if result[k] is not None else None
            for k in ("passed_examined", "mc_targets_met", "witness_also_passes_held_gates"):
                result[k] = result[k].lower() == "true" if result[k] is not None else None
            return result
    swapped = any((r["tf2"].casefold(), r["tf1"].casefold()) == target for r in rows)
    extra = f"; the reverse order is listed. Try: helixpair atlas {right} {left}" if swapped else ""
    raise ValueError(f"No published ordered row for {left} / {right}{extra}")


def main(argv=None):
    cli = argparse.ArgumentParser(prog="helixpair", description="Interpret transcription-factor pair enrichment.")
    cli.add_argument("--version", action="version", version=__version__)
    sub = cli.add_subparsers(dest="action", required=True)
    ex = sub.add_parser("examples", help="Write worked examples for the panel, reference bank and four-state assay")
    ex.add_argument("directory", type=Path)
    panel = sub.add_parser("panel", help="Audit one independent-binding contrast on your finite panel")
    panel.add_argument("input", type=Path, help="UTF-8 panel JSON in the example format")
    bank = sub.add_parser("bank", help="Check feasible single-factor explanations in your own empirical reference bank")
    bank.add_argument("input", type=Path, help="CSV or CSV.gz with one row per pair and reference")
    bank.add_argument("--opportunities", type=Path, help="Compute reference contrasts from weighted pre-selection opportunities")
    bank.add_argument("--tau", type=float, default=0.02, help="Count KL rise budget at each end (default 0.02)")
    bank.add_argument("--zeta", type=float, default=0.01, help="Balanced BCE rise budget at each end (default 0.01)")
    atlas = sub.add_parser("atlas", help="Look up an ordered TF pair in the published human atlas audit")
    atlas.add_argument("left")
    atlas.add_argument("right")
    states = sub.add_parser("four-state", help="Decompose your U, S, P, D count table by reaction")
    states.add_argument("input", type=Path, help="CSV or CSV.gz with pair,rep,insert,U,S,P,D")
    states.add_argument("--min-count", type=int, default=5, help="Require this many reads in each state (default 5)")
    states.add_argument("--pseudocount", type=float, default=0.5, help="Added to each count (default 0.5)")
    states.add_argument("--reference", help="Compare each insert with this insert within each pair and replicate")
    reads = sub.add_parser("profile", help="Count exact motif pairs by gap in a fixed-length FASTQ or FASTQ.gz")
    reads.add_argument("input", type=Path)
    reads.add_argument("--motif", action="append", required=True, help="LEFT.RIGHT in the written orientation; repeat for other orientations")
    reads.add_argument("--length", type=int, required=True, help="Expected insert length in bases")
    reads.add_argument("--max-gap", type=int, required=True, help="Largest nonnegative gap to count")
    reads.add_argument("--min-phred", type=int, default=0, help="Require this Phred+33 quality at every base (default 0)")
    for command in (panel, bank, atlas, states, reads):
        command.add_argument("--out", type=Path, help="Write output to a file (default stdout)")
    args = cli.parse_args(argv)
    try:
        if args.action == "examples":
            args.directory.mkdir(parents=True, exist_ok=True)
            for name in TEMPLATES:
                dest = args.directory / name
                if dest.exists() and dest.read_bytes() != EXAMPLES.joinpath(name).read_bytes():
                    raise ValueError(f"{dest} already contains a different file")
            for name in TEMPLATES:
                (args.directory / name).write_bytes(EXAMPLES.joinpath(name).read_bytes())
            print("Examples:", args.directory.resolve())
            return 0
        inputs = [getattr(args, key, None) for key in ("input", "opportunities")]
        if args.out and any(path and args.out.resolve() == path.resolve() for path in inputs):
            raise ValueError("Choose an output path distinct from the input")
        if args.action in ("four-state", "profile", "bank"):
            if args.action == "bank":
                rows = audit(args.input, args.tau, args.zeta, args.opportunities)
            elif args.action == "profile":
                rows = profile(args.input, args.motif, args.length, args.max_gap, args.min_phred)
            else:
                rows = state_rows(args.input, args.min_count, args.pseudocount, args.reference)
            with output_file(args.out) as dest:
                writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        else:
            result = (lookup(args.left, args.right) if args.action == "atlas" else
                      evaluate(json.loads(args.input.read_text(encoding="utf-8-sig"))))
            with output_file(args.out) as dest:
                print(json.dumps(result, indent=2, allow_nan=False), file=dest)
    except (KeyError, ValueError, TypeError, OSError) as error:
        cli.exit(2, f"helixpair: {error}\n")
    return 0
