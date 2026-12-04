"""Placement counts, backgrounds and constant ligand flanks."""
import numpy as np

GMAX, LINS, K = 24, 40, 6
NPOS = np.array([LINS - 2 * K - d + 1 for d in range(GMAX + 1)], dtype=float)
CODE = {b: i for i, b in enumerate("ACGT")}


LEFT_CONSTANT = "ACACTCTTTCCCTACACGACGCTCTTCCGATC"      # Xie et al. 2025 Supplementary Table S1: common 5' ligand sequence
RIGHT_CONSTANT = "ATCGTATGCCGTCTTCTGCTTGCCGACTCCG"       # reverse complement of the constant part of the barcoded reverse primers
FLANK = 32


def ligand_flanks(barcode: str) -> tuple[np.ndarray, np.ndarray]:
    """Constant sequences on either side of the 40-nt insert of a CAP-SELEX ligand (FLANK nt each, barcodes included)."""
    left_bc, right_bc = barcode.split("40N")
    left = (LEFT_CONSTANT + left_bc)[-FLANK:]
    right = (right_bc + RIGHT_CONSTANT)[:FLANK]
    return np.array([CODE[b] for b in left]), np.array([CODE[b] for b in right])


def backgrounds(n_rows: int, r: int, d: int) -> dict[str, np.ndarray]:
    """Boolean masks (rows, gaps) of the background configurations of the three contrasts."""
    gaps = np.arange(GMAX + 1)
    overall = np.ones((n_rows, GMAX + 1), bool)
    overall[r, np.abs(gaps - d) <= 1] = False
    spacing = np.zeros_like(overall)
    spacing[r, np.abs(gaps - d) >= 2] = True
    orientation = np.zeros_like(overall)
    orientation[:, d] = True
    orientation[r, d] = False
    return dict(overall=overall, spacing=spacing, orientation=orientation)
