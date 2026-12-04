"""Sliding-window features and model used by the deposited reference fits."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_CODE = np.full(256, 4, dtype=np.int64)
for _i, _b in enumerate("ACGT"):
    _CODE[ord(_b)] = _i


def encode(seqs) -> torch.Tensor:
    """Integer codes (A0 C1 G2 T3 N4) of equally long DNAs, shape (n, L)."""
    seqs = list(seqs)
    arr = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(len(seqs), -1)
    return torch.from_numpy(_CODE[arr])


def features(codes: torch.Tensor, device):
    """Forward and reverse-complement feature maps (4 mononucleotide + 16 dinucleotide channels) and the map of known bases.

    Dinucleotide channel 4*first+second at position j describes bases j and j+1; windows that contain N are excluded later.
    """
    codes = codes.to(device)
    known = codes < 4
    fwd = (F.one_hot(codes.clamp(max=3), 4).float() * known.unsqueeze(-1)).transpose(1, 2)      # (n, 4, L)
    out = []
    for x in (fwd, fwd.flip(1).flip(2)):
        pair = (x[:, :, None, :-1] * x[:, None, :, 1:]).reshape(len(x), 16, -1)
        out.append(torch.cat([x, F.pad(pair, (0, 1))], 1))                                      # (n, 20, L)
    return out[0], out[1], known.float().unsqueeze(1)


class SlidingWindow(nn.Module):
    def __init__(self, width: int, mono=None, dinucleotide: bool = True, train_matrix: bool = True, noise: float = 0.0, generator=None):
        super().__init__()
        m = torch.zeros(4, width) if mono is None else torch.as_tensor(np.asarray(mono), dtype=torch.float32).clone()
        if noise:
            m = m + noise * torch.randn(m.shape, generator=generator)
        self.mono = nn.Parameter(m, requires_grad=train_matrix)
        self.di = nn.Parameter(torch.zeros(16, width - 1), requires_grad=train_matrix) if dinucleotide else None
        self.log_a = nn.Parameter(torch.zeros(()))
        self.c = nn.Parameter(torch.zeros(()))
        self.b = nn.Parameter(torch.zeros(()))
        self.width = width

    def kernel(self) -> torch.Tensor:
        di = torch.zeros(16, self.width, device=self.mono.device) if self.di is None else F.pad(self.di, (0, 1))
        return torch.cat([self.mono, di], 0).unsqueeze(0)                                       # (1, 20, w)

    def log_affinity(self, feats) -> torch.Tensor:
        """log K(x): log-sum over all complete windows and both strands (windows with N are excluded)."""
        fwd, rev, known = feats
        k = self.kernel()
        valid = F.conv1d(known, torch.ones(1, 1, self.width, device=known.device)).squeeze(1) >= self.width - 0.5
        both = torch.cat([F.conv1d(fwd, k).squeeze(1), F.conv1d(rev, k).squeeze(1).flip(1)], 1)
        both = both.masked_fill(~torch.cat([valid, valid], 1), float("-inf"))
        return torch.logsumexp(both, 1)

    def forward(self, feats) -> torch.Tensor:
        return torch.exp(self.log_a) * torch.logaddexp(self.log_affinity(feats), self.c) + self.b
