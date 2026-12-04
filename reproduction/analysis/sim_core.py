"""Oriented reference kernels and mixture sampling for independent rescoring."""
from __future__ import annotations
import numpy as np
import torch
import refmodels as rm
import audit_engine as ae
from refmodels import bp

K, LINS, GAPS = 6, 40, 29
CODE = {b: i for i, b in enumerate("ACGT")}


class Truth:
    """Oriented kernels of a TF in top-strand coordinates.

    mono[s, u, b]      energy of base b at window offset u (s = 0 forward, 1 reverse strand)
    di[s, u, b, b2]    energy of the dinucleotide (b at u, b2 at u + 1)
    """

    def __init__(self, st: dict, device):
        self.state = st
        m = st["mono"].double()                                   # (4, w)
        w = m.shape[1]
        d = st["di"].double() if st.get("di") is not None else torch.zeros(16, w - 1, dtype=torch.float64)
        mono_f = m.T                                              # (w, 4)
        di_f = d.T.reshape(w - 1, 4, 4)                           # [u, b, b2] = di[4 b + b2, u]
        mono_r = m.flip(0).flip(1).T                              # [u, b] = mono[3 - b, w - 1 - u]
        di_r = d.T.reshape(w - 1, 4, 4).flip(0).flip(1).flip(2).transpose(1, 2)   # [u, b, b2] = di[4 (3 - b2) + (3 - b), w - 2 - u]
        self.w = w
        self.mono = torch.stack([mono_f, mono_r]).to(device)
        self.di = torch.stack([di_f, di_r]).to(device)
        self.c = float(st["c"])
        self.model = rm.model_from_state(st).to(device)

    def n_starts(self, L: int) -> int:
        return L - self.w + 1

    def n_placements(self, L: int) -> int:
        return 2 * self.n_starts(L) + 1                           # last index: absent

    def kmer_alignment(self, kmer: str) -> tuple[float, int, int]:
        """Best (score, strand, offset) of a k-mer inside the window (column-centred mononucleotide + dinucleotide energies)."""
        codes = [CODE[b] for b in kmer]
        mono = self.mono - self.mono.mean(2, keepdim=True)
        di = self.di - self.di.mean((2, 3), keepdim=True)
        best = (-np.inf, 0, 0)
        for s in (0, 1):
            for u in range(self.w - len(codes) + 1):
                v = sum(float(mono[s, u + t, b]) for t, b in enumerate(codes))
                v += sum(float(di[s, u + t, codes[t], codes[t + 1]]) for t in range(len(codes) - 1))
                if v > best[0]:
                    best = (v, s, u)
        return best


def potentials(tfs: list[Truth], placements: list[torch.Tensor], L: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(placements[0])
    phi = torch.zeros(n, L, 4, dtype=torch.float64, device=device)
    psi = torch.zeros(n, L - 1, 4, 4, dtype=torch.float64, device=device)
    for tf, p in zip(tfs, placements):
        ns = tf.n_starts(L)
        idx = torch.nonzero(p < 2 * ns).squeeze(1)
        if not len(idx):
            continue
        s, i = p[idx] // ns, p[idx] % ns
        pos = i[:, None] + torch.arange(tf.w, device=device)[None, :]
        phi.index_put_((idx[:, None], pos), tf.mono[s], accumulate=True)
        psi.index_put_((idx[:, None], pos[:, :-1]), tf.di[s], accumulate=True)
    return phi, psi


def forward(phi: torch.Tensor, psi: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
    """Forward messages alpha (n, L, 4); prior (L, 4) is 0 for allowed and -inf for excluded bases."""
    n, L, _ = phi.shape
    alpha = torch.empty_like(phi)
    alpha[:, 0] = phi[:, 0] + prior[0]
    for p in range(L - 1):
        alpha[:, p + 1] = torch.logsumexp(alpha[:, p, :, None] + psi[:, p], 1) + phi[:, p + 1] + prior[p + 1]
    return alpha


def backward_sample(alpha: torch.Tensor, psi: torch.Tensor, generator) -> torch.Tensor:
    n, L, _ = alpha.shape
    gumbel = -torch.log(-torch.log(torch.rand(n, L, 4, generator=generator, device=alpha.device, dtype=torch.float64).clamp_min(1e-300)))
    x = torch.empty(n, L, dtype=torch.int64, device=alpha.device)
    x[:, L - 1] = torch.argmax(alpha[:, L - 1] + gumbel[:, L - 1], 1)
    rows = torch.arange(n, device=alpha.device)
    for p in range(L - 2, -1, -1):
        x[:, p] = torch.argmax(alpha[:, p] + psi[:, p][rows, :, x[:, p + 1]] + gumbel[:, p], 1)
    return x


def ligand_prior(barcode: str | None, device) -> tuple[torch.Tensor, int, int]:
    """Prior (L, 4), ligand length and insert start.  barcode None: the bare 40-nt insert."""
    if barcode is None:
        return torch.zeros(LINS, 4, dtype=torch.float64, device=device), LINS, 0
    left, right = ae.ligand_flanks(barcode)
    L = len(left) + LINS + len(right)
    prior = torch.zeros(L, 4, dtype=torch.float64, device=device)
    for offset, flank in ((0, left), (len(left) + LINS, right)):
        block = torch.full((len(flank), 4), -torch.inf, dtype=torch.float64, device=device)
        block[torch.arange(len(flank)), torch.as_tensor(flank)] = 0.0
        prior[offset:offset + len(flank)] = block
    return prior, L, len(left)


class Mixture:
    """Component log-weights of one or two TFs on a ligand; draws reads exactly."""

    def __init__(self, tfs: list[Truth], barcode: str | None, device, chunk: int = 8192):
        self.tfs, self.device = tfs, device
        self.prior, self.L, self.start = ligand_prior(barcode, device)
        sizes = [tf.n_placements(self.L) for tf in tfs]
        grids = torch.meshgrid(*[torch.arange(s, device=device) for s in sizes], indexing="ij")
        self.placements = [g.reshape(-1) for g in grids]
        logz, alphas, psis = [], [], []
        for a in range(0, len(self.placements[0]), chunk):
            pl = [p[a:a + chunk] for p in self.placements]
            phi, psi = potentials(tfs, pl, self.L, device)
            alpha = forward(phi, psi, self.prior)
            logz.append(torch.logsumexp(alpha[:, -1], 1))
            alphas.append(alpha.float())            # messages of every component, kept for backward sampling
            psis.append(psi.float())
        self.logz, self.alpha, self.psi = torch.cat(logz), torch.cat(alphas), torch.cat(psis)
        for tf, p in zip(tfs, self.placements):
            self.logz = self.logz + torch.where(p == tf.n_placements(self.L) - 1, tf.c, 0.0)

    def overlap(self) -> torch.Tensor:
        """Components in which both TFs are placed and their windows share a position."""
        a, b = self.tfs
        pa, pb = self.placements
        na, nb = a.n_starts(self.L), b.n_starts(self.L)
        ia, ib = pa % na, pb % nb
        return (pa < 2 * na) & (pb < 2 * nb) & (ia < ib + b.w) & (ib < ia + a.w)

    def relative(self, strand_a: int, strand_b: int, offset: int) -> torch.Tensor:
        """Components with A on strand_a, B on strand_b and start_B - start_A = offset."""
        a, b = self.tfs
        pa, pb = self.placements
        na, nb = a.n_starts(self.L), b.n_starts(self.L)
        return (pa < 2 * na) & (pb < 2 * nb) & (pa // na == strand_a) & (pb // nb == strand_b) & ((pb % nb) - (pa % na) == offset)

    def sample(self, n: int, generator, log_weight: torch.Tensor | None = None, chunk: int = 100_000) -> torch.Tensor:
        """n inserts (n, 40) drawn from the mixture; log_weight is added to the component log-weights (log omega, exclusions)."""
        logits = self.logz if log_weight is None else self.logz + log_weight
        probs = torch.softmax(logits, 0)
        comp = torch.multinomial(probs, n, replacement=True, generator=generator)
        out = []
        for a in range(0, n, chunk):
            c = comp[a:a + chunk]
            m = len(c)
            x = torch.empty(m, self.L, dtype=torch.int64, device=self.device)
            gumbel = -torch.log(-torch.log(torch.rand(m, self.L, 4, generator=generator, device=self.device).clamp_min(1e-30)))
            x[:, self.L - 1] = torch.argmax(self.alpha[c, self.L - 1] + gumbel[:, self.L - 1], 1)
            for p in range(self.L - 2, -1, -1):
                x[:, p] = torch.argmax(self.alpha[c, p] + self.psi[c, p, :, x[:, p + 1]] + gumbel[:, p], 1)
            out.append(x[:, self.start:self.start + LINS])
        return torch.cat(out)


def kmer_matches(codes: torch.Tensor, kmer: str) -> torch.Tensor:
    k = torch.as_tensor([CODE[b] for b in kmer], device=codes.device)
    return (codes.unfold(1, K, 1) == k).all(2)
