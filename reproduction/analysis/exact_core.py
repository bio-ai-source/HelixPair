"""Independent importance-sampling rescoring of the fitted reference pairs."""
from __future__ import annotations
import numpy as np
import torch
import sim_core as sm
from sim_core import ae, bp, rm

GMAX, K = ae.GMAX, sm.K
NPOS = ae.NPOS
CHUNK = 20_000


def full_ligands(inserts: torch.Tensor, barcode: str) -> torch.Tensor:
    left, right = ae.ligand_flanks(barcode)
    n = len(inserts)
    return torch.cat([torch.as_tensor(left, device=inserts.device).expand(n, -1), inserts, torch.as_tensor(right, device=inserts.device).expand(n, -1)], 1)


def single_window(state: dict, barcode: str) -> dict:
    """Single-window form of a fitted reference: energies times the exponent a, a = 1, and the non-specific term set to
    a times the median of log(K + exp(c)) over uniform ligands with the constant flanks.  Used for proposals only."""
    a = float(torch.exp(state["log_a"]))
    out = {k: v.clone() for k, v in state.items()}
    out["mono"] = state["mono"] * a
    if out.get("di") is not None:
        out["di"] = state["di"] * a
    out["log_a"], out["b"] = torch.zeros(()), torch.zeros(())
    fitted = rm.model_from_state(state)
    u = torch.randint(0, 4, (4_000, sm.LINS), generator=torch.Generator().manual_seed(20261130))
    with torch.no_grad():
        feats = bp.features(full_ligands(u, barcode), torch.device("cpu"))
        out["c"] = (a * torch.logaddexp(fitted.log_affinity(feats), fitted.c).median()).reshape(())
    return out


class Proposal:
    """Mixture of exact samplers over pairs of reference forms.

    forms_a, forms_b   state dicts of reference forms of the two TFs (name -> fitted state);
    components         list of (name of A's form, name of B's form, share).
    The forward messages of at most `keep` components are held on the device; the others are rebuilt when sampled.
    """

    def __init__(self, forms_a: dict, forms_b: dict, components: list, barcode: str, device, keep: int = 7):
        self.barcode, self.device = barcode, device
        self.a = {n: sm.Truth(single_window(forms_a[n], barcode), device) for n in sorted({c[0] for c in components})}
        self.b = {n: sm.Truth(single_window(forms_b[n], barcode), device) for n in sorted({c[1] for c in components})}
        total = sum(c[2] for c in components)
        self.parts = []
        for i, (na, nb, share) in enumerate(components):
            mix = sm.Mixture([self.a[na], self.b[nb]], barcode, device)
            self.parts.append(dict(a=na, b=nb, share=share / total, logz=float(torch.logsumexp(mix.logz, 0)), mix=mix if i < keep else None))
            del mix

    def sample(self, n: int, generator) -> torch.Tensor:
        """n inserts; every component contributes its share (deterministic mixture sampling)."""
        out = []
        for p in self.parts:
            mix = p["mix"] if p["mix"] is not None else sm.Mixture([self.a[p["a"]], self.b[p["b"]]], self.barcode, self.device)
            out.append(mix.sample(max(1, int(round(p["share"] * n))), generator))
            del mix
        return torch.cat(out)

    def log_q(self, feats) -> torch.Tensor:
        """log density of the mixture (up to a constant) of complete ligands."""
        ua = {n: w.model(feats).double() for n, w in self.a.items()}
        ub = {n: w.model(feats).double() for n, w in self.b.items()}
        return torch.logsumexp(torch.stack([np.log(p["share"]) + ua[p["a"]] + ub[p["b"]] - p["logz"] for p in self.parts]), 0)


def carriers(inserts: torch.Tensor, rows: list) -> tuple[torch.Tensor, torch.Tensor]:
    """Indices of the inserts that carry a configuration (d <= 24) of a row and their occurrence counts (n, rows * 25)."""
    n = len(inserts)
    occ = torch.zeros(n, len(rows) * (GMAX + 1), dtype=torch.uint8, device=inserts.device)
    both = (inserts, (3 - inserts).flip(1))
    for r, (k1, k2) in enumerate(rows):
        for strand in both:
            m1, m2 = sm.kmer_matches(strand, k1), sm.kmer_matches(strand, k2)
            cand = torch.nonzero(m1.any(1) & m2.any(1)).squeeze(1)
            if not len(cand):
                continue
            a, b = m1[cand], m2[cand]
            for d in range(GMAX + 1):
                shift = K + d
                occ[cand, r * (GMAX + 1) + d] += (a[:, :a.shape[1] - shift] & b[:, shift:]).sum(1).to(torch.uint8)
    keep = torch.nonzero(occ.any(1)).squeeze(1)
    return keep, occ[keep]


class Reads:
    """Carrier reads accumulated over batches, with the logits of a set of models and the log proposal density."""

    def __init__(self, proposal: Proposal, rows: list, models: dict, device):
        self.proposal, self.rows, self.models, self.device = proposal, rows, models, device
        self.codes, self.occ, self.logq = [], [], []
        self.z = {name: [] for name in models}
        self.drawn = 0

    def add(self, n: int, generator) -> None:
        inserts = self.proposal.sample(n, generator)
        self.drawn += len(inserts)
        for start in range(0, len(inserts), 250_000):
            block = inserts[start:start + 250_000]
            keep, occ = carriers(block, self.rows)
            if not len(keep):
                continue
            codes = full_ligands(block[keep], self.proposal.barcode)
            self.codes.append(codes.cpu().to(torch.uint8))
            self.occ.append(occ)
            with torch.no_grad():
                for i in range(0, len(codes), CHUNK):
                    feats = bp.features(codes[i:i + CHUNK], self.device)
                    self.logq.append(self.proposal.log_q(feats).float())
                    for name, model in self.models.items():
                        self.z[name].append(model(feats))

    def finish(self) -> None:
        self.codes = [torch.cat(self.codes)] if self.codes else []
        self.occ = [torch.cat(self.occ)] if self.occ else []
        self.logq = [torch.cat(self.logq)] if self.logq else []
        self.z = {k: ([torch.cat(v)] if v else []) for k, v in self.z.items()}

    @property
    def n(self) -> int:
        return int(sum(len(o) for o in self.occ))

    def cat(self, name: str) -> torch.Tensor:
        v = self.z[name]
        if len(v) > 1:
            self.z[name] = v = [torch.cat(v)]
        return v[0]

    def matrix(self) -> torch.Tensor:
        if len(self.occ) > 1:
            self.occ = [torch.cat(self.occ)]
        return self.occ[0]

    def log_density(self) -> torch.Tensor:
        if len(self.logq) > 1:
            self.logq = [torch.cat(self.logq)]
        return self.logq[0]


def unit_masks(n_rows: int, r: int, d: int, device) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Indicator vectors (rows * 25) of the preferred configuration and of the background, and their placement counts."""
    mask = ae.backgrounds(n_rows, r, d)["overall"]
    star = np.zeros((n_rows, GMAX + 1))
    star[r, d] = 1
    npos_bg = float((NPOS[None, :] * mask).sum())
    return (torch.as_tensor(star.reshape(-1), device=device, dtype=torch.float64),
            torch.as_tensor(mask.reshape(-1).astype(float), device=device), float(NPOS[d]), npos_bg)
