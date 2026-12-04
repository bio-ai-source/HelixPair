"""Check the deposited vector illustrations and their scientific labels."""
from pathlib import Path
import pymupdf

figures = Path(__file__).resolve().parents[1] / "latex/figures"
for name, labels in {
    "fig1_overview.pdf": ("Equal marginal inputs", "Count contrasts", "positive in bank", "Feasible examples"),
    "fig7h_coop_imported.pdf": ("Edit direction by reference",),
}.items():
    with pymupdf.open(figures / name) as document:
        text = " ".join(document[0].get_text().split())
        if len(document) != 1 or not all(label in text for label in labels):
            raise ValueError(f"Unexpected scientific labels in {name}")
    print(name, "verified")
