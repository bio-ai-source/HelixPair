from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from helixpair.constants import DEFAULT_OFFSETS, ORIENTATION_TO_INDEX


class TFHierarchyEmbedding(nn.Module):
    def __init__(
        self,
        num_families: int,
        num_subfamilies: int,
        num_paralogs: int,
        num_tfs: int,
        embedding_dim: int = 32,
    ):
        super().__init__()
        self.family = nn.Embedding(num_families, embedding_dim)
        self.subfamily = nn.Embedding(num_subfamilies, embedding_dim)
        self.paralog = nn.Embedding(num_paralogs, embedding_dim)
        self.identity = nn.Embedding(num_tfs, embedding_dim)
        self.proj = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim * 2),
            nn.GELU(),
            nn.LayerNorm(embedding_dim * 2),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )

    def forward(
        self,
        family_id: torch.Tensor,
        subfamily_id: torch.Tensor,
        paralog_id: torch.Tensor,
        tf_id: torch.Tensor,
    ) -> torch.Tensor:
        return self.proj(
            torch.cat(
                [
                    self.family(family_id),
                    self.subfamily(subfamily_id),
                    self.paralog(paralog_id),
                    self.identity(tf_id),
                ],
                dim=-1,
            )
        )


class FlatTFEmbedding(nn.Module):
    def __init__(self, num_tfs: int, embedding_dim: int = 32):
        super().__init__()
        self.identity = nn.Embedding(num_tfs, embedding_dim)

    def forward(
        self,
        family_id: torch.Tensor,
        subfamily_id: torch.Tensor,
        paralog_id: torch.Tensor,
        tf_id: torch.Tensor,
    ) -> torch.Tensor:
        del family_id, subfamily_id, paralog_id
        return self.identity(tf_id)


class SharedTFEmbedding(nn.Module):
    """Trainable TF-agnostic context for genuine unseen-TF transfer.

    CAP-SELEX Phase 2 contains TFs without monomer-only Phase-1 examples.
    Looking up their untouched random identity/hierarchy rows is not a valid
    generalization mechanism. This embedding uses one learned context for
    every TF, leaving anchor and masked-interface content to carry TF-specific
    evidence.
    """

    def __init__(self, embedding_dim: int = 32):
        super().__init__()
        self.shared = nn.Embedding(1, embedding_dim)

    def forward(
        self,
        family_id: torch.Tensor,
        subfamily_id: torch.Tensor,
        paralog_id: torch.Tensor,
        tf_id: torch.Tensor,
    ) -> torch.Tensor:
        del family_id, subfamily_id, paralog_id
        return self.shared(torch.zeros_like(tf_id))


class MonomerEnergyHead(nn.Module):
    def __init__(self, sequence_channels: int = 5, embedding_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(sequence_channels, hidden_dim, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _offset_latents(
        self,
        offset_tensors: torch.Tensor,
        tf_embedding: torch.Tensor,
    ) -> torch.Tensor:
        batch, num_offsets, channels, width = offset_tensors.shape
        flat = offset_tensors.reshape(batch * num_offsets, channels, width)
        encoded = self.encoder(flat)
        pooled = self.pool(encoded).squeeze(-1).reshape(batch, num_offsets, -1)
        return pooled

    def _marginalize(
        self,
        pooled: torch.Tensor,
        tf_embedding: torch.Tensor,
        temperature: float = 1.0,
        use_anchor_refinement: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_offsets = pooled.shape[1]
        expanded_embedding = tf_embedding.unsqueeze(1).expand(-1, num_offsets, -1)
        energies = self.head(torch.cat([pooled, expanded_embedding], dim=-1)).squeeze(-1)
        if use_anchor_refinement and num_offsets > 1:
            weights = torch.softmax(-energies / max(temperature, 1e-6), dim=-1)
            marginal = -(torch.logsumexp(-energies / max(temperature, 1e-6), dim=-1) * max(temperature, 1e-6))
        else:
            center_index = num_offsets // 2
            weights = torch.zeros_like(energies)
            weights[:, center_index] = 1.0
            marginal = energies[:, center_index]
        return marginal, weights

    def forward(
        self,
        offset_tensors: torch.Tensor,
        tf_embedding: torch.Tensor,
        temperature: float = 1.0,
        use_anchor_refinement: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self._offset_latents(offset_tensors, tf_embedding)
        return self._marginalize(
            pooled,
            tf_embedding,
            temperature=temperature,
            use_anchor_refinement=use_anchor_refinement,
        )

    def forward_with_latent(
        self,
        offset_tensors: torch.Tensor,
        tf_embedding: torch.Tensor,
        temperature: float = 1.0,
        use_anchor_refinement: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled = self._offset_latents(offset_tensors, tf_embedding)
        marginal, weights = self._marginalize(
            pooled,
            tf_embedding,
            temperature=temperature,
            use_anchor_refinement=use_anchor_refinement,
        )
        expected_latent = (
            weights.detach().unsqueeze(-1) * pooled.detach()
        ).sum(dim=1)
        return marginal, weights, expected_latent


class AnchorPosteriorPairContext(nn.Module):
    """Shared content context derived only from frozen monomer offset posteriors."""

    def __init__(
        self,
        num_offsets: int,
        embedding_dim: int = 32,
        hidden_dim: int = 16,
        initial_gain: float = 0.1,
        bounded_gain: bool = False,
        max_gain: float = 0.25,
    ):
        super().__init__()
        if int(num_offsets) < 2:
            raise ValueError("Anchor-posterior context requires at least two offsets.")
        if float(initial_gain) <= 0.0:
            raise ValueError("initial_gain must be positive.")
        if float(max_gain) <= 0.0:
            raise ValueError("max_gain must be positive.")
        if bool(bounded_gain) and float(initial_gain) >= float(max_gain):
            raise ValueError("Bounded initial_gain must be smaller than max_gain.")
        self.num_offsets = int(num_offsets)
        coordinates = torch.linspace(-1.0, 1.0, self.num_offsets)
        self.register_buffer("coordinates", coordinates, persistent=False)
        self.log_num_offsets = math.log(float(self.num_offsets))
        hidden_dim = max(int(hidden_dim), 4)
        self.projector = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        final_layer = self.projector[-1]
        if not isinstance(final_layer, nn.Linear):
            raise TypeError("Anchor-posterior projector must end in a linear layer.")
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)
        self.bounded_gain = bool(bounded_gain)
        self.max_gain = float(max_gain)
        initial_log_gain = (
            math.log(float(initial_gain) / (self.max_gain - float(initial_gain)))
            if self.bounded_gain
            else math.log(float(initial_gain))
        )
        self.log_gain = nn.Parameter(torch.tensor(initial_log_gain))

    def summarize(self, weights: torch.Tensor) -> torch.Tensor:
        if weights.ndim != 2 or weights.shape[-1] != self.num_offsets:
            raise ValueError(
                f"Expected posterior weights shaped [batch, {self.num_offsets}]."
            )
        probabilities = weights.detach().clamp_min(1.0e-8)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
        coordinates = self.coordinates.to(
            dtype=probabilities.dtype,
            device=probabilities.device,
        )
        mean = (probabilities * coordinates).sum(dim=-1)
        variance = (
            probabilities * (coordinates.unsqueeze(0) - mean.unsqueeze(-1)).square()
        ).sum(dim=-1)
        entropy = -(
            probabilities * probabilities.log()
        ).sum(dim=-1) / self.log_num_offsets
        peak = probabilities.max(dim=-1).values
        return torch.stack([mean, variance, entropy, peak], dim=-1)

    def forward(
        self,
        embedding: torch.Tensor,
        posterior_weights: torch.Tensor,
    ) -> torch.Tensor:
        # The pair branch receives only four bounded alignment statistics, never
        # the raw anchor tensor or a trainable monomer latent.
        context = self.projector(self.summarize(posterior_weights))
        if self.bounded_gain:
            context = torch.tanh(context)
            gain = self.max_gain * torch.sigmoid(self.log_gain)
        else:
            gain = torch.nn.functional.softplus(self.log_gain)
        return embedding + gain * context


class MonomerLatentPairContext(nn.Module):
    """Bounded shared adapter over a detached monomer binding-mode latent."""

    def __init__(
        self,
        monomer_hidden_dim: int,
        embedding_dim: int = 32,
        bottleneck_dim: int = 16,
        initial_gain: float = 0.05,
        max_gain: float = 0.2,
    ):
        super().__init__()
        if float(initial_gain) <= 0.0 or float(initial_gain) >= float(max_gain):
            raise ValueError("initial_gain must be positive and smaller than max_gain.")
        self.max_gain = float(max_gain)
        bottleneck_dim = max(int(bottleneck_dim), 4)
        self.projector = nn.Sequential(
            nn.LayerNorm(int(monomer_hidden_dim)),
            nn.Linear(int(monomer_hidden_dim), bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, embedding_dim),
        )
        final_layer = self.projector[-1]
        if not isinstance(final_layer, nn.Linear):
            raise TypeError("Monomer-latent projector must end in a linear layer.")
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)
        initial_logit = math.log(
            float(initial_gain) / (self.max_gain - float(initial_gain))
        )
        self.log_gain = nn.Parameter(torch.tensor(initial_logit))

    def forward(
        self,
        embedding: torch.Tensor,
        monomer_latent: torch.Tensor,
    ) -> torch.Tensor:
        context = torch.tanh(self.projector(monomer_latent.detach()))
        gain = self.max_gain * torch.sigmoid(self.log_gain)
        return embedding + gain * context


class GeometryResidualHead(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 32,
        geometry_dim: int = 19,
        rank: int = 8,
        num_gap_bins: int = 25,
        helical_order: int = 2,
    ):
        super().__init__()
        self.left_proj = nn.Linear(embedding_dim, rank)
        self.right_proj = nn.Linear(embedding_dim, rank)
        self.geometry_proj = nn.Sequential(
            nn.Linear(geometry_dim, rank * 2),
            nn.GELU(),
            nn.Linear(rank * 2, rank),
        )
        distribution_dim = embedding_dim * 2 + rank * 2
        self.distribution_head = nn.Sequential(
            nn.Linear(distribution_dim, distribution_dim),
            nn.GELU(),
            nn.Linear(distribution_dim, distribution_dim // 2),
            nn.GELU(),
        )
        self.gap_classifier = nn.Linear(distribution_dim // 2, num_gap_bins)
        self.orientation_classifier = nn.Linear(distribution_dim // 2, len(ORIENTATION_TO_INDEX))
        self.helical_start = 7
        self.helical_dim = max(0, min(int(geometry_dim) - self.helical_start, 2 * int(helical_order)))
        if self.helical_dim > 0:
            self.helical_head = nn.Sequential(
                nn.Linear(self.helical_dim + embedding_dim, rank),
                nn.GELU(),
                nn.Linear(rank, 1),
            )
            self.helical_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        else:
            self.helical_head = None
            self.helical_scale = None

    def forward(
        self,
        left_embedding: torch.Tensor,
        right_embedding: torch.Tensor,
        geometry_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        left_rank = self.left_proj(left_embedding)
        right_rank = self.right_proj(right_embedding)
        geometry_rank = self.geometry_proj(geometry_features)
        residual = (left_rank * right_rank * geometry_rank).sum(dim=-1)
        if self.helical_head is not None and geometry_features.shape[-1] >= self.helical_start + self.helical_dim:
            helical_features = geometry_features[:, self.helical_start : self.helical_start + self.helical_dim]
            helical_strength = helical_features.abs().mean(dim=-1)
            helical_residual = self.helical_head(torch.cat([helical_features, left_embedding * right_embedding], dim=-1)).squeeze(-1)
            residual = residual + self.helical_scale * helical_strength * helical_residual
        distribution_hidden = self.distribution_head(torch.cat([left_embedding, right_embedding, left_rank, geometry_rank], dim=-1))
        return residual, self.gap_classifier(distribution_hidden), self.orientation_classifier(distribution_hidden)


class BridgeResidualHead(nn.Module):
    def __init__(
        self,
        input_channels: int = 13,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        kernel_size: int = 7,
        pair_context_mode: str = "product",
        pooling_mode: str = "max",
        pool_bins: int = 8,
        geometry_dim: int | None = None,
        geometry_conditioned: bool = False,
    ):
        super().__init__()
        if pair_context_mode not in {"none", "product", "ordered"}:
            raise ValueError(
                "pair_context_mode must be 'none', 'product', or 'ordered'."
            )
        self.pair_context_mode = pair_context_mode
        if pooling_mode not in {"max", "pair_attention", "pyramid"}:
            raise ValueError(
                "pooling_mode must be 'max', 'pair_attention', or 'pyramid'."
            )
        self.pooling_mode = pooling_mode
        if int(pool_bins) <= 0:
            raise ValueError("pool_bins must be positive.")
        self.pool_bins = int(pool_bins)
        self.geometry_conditioned = bool(geometry_conditioned)
        if self.geometry_conditioned:
            if geometry_dim is None or int(geometry_dim) <= 0:
                raise ValueError(
                    "geometry_conditioned bridge requires a positive geometry_dim."
                )
            gate_hidden = max(hidden_dim // 2, 1)
            self.geometry_gate = nn.Sequential(
                nn.Linear(int(geometry_dim), gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, 1),
            )
            final_gate = self.geometry_gate[-1]
            if not isinstance(final_gate, nn.Linear):
                raise TypeError("Geometry gate must end in a linear layer.")
            nn.init.zeros_(final_gate.weight)
            nn.init.zeros_(final_gate.bias)
        else:
            self.geometry_gate = None
        kernel_size = max(int(kernel_size), 3)
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_sizes = [kernel_size, max(kernel_size - 2, 3), max(kernel_size - 4, 3)]
        encoder_layers: list[nn.Module] = [
            nn.Conv1d(input_channels, hidden_dim, kernel_size=kernel_sizes[0], padding=kernel_sizes[0] // 2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_sizes[1], padding=kernel_sizes[1] // 2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_sizes[2], padding=kernel_sizes[2] // 2),
            nn.GELU(),
        ]
        if pooling_mode == "max":
            encoder_layers.append(nn.AdaptiveMaxPool1d(1))
        self.encoder = nn.Sequential(*encoder_layers)
        self.bridge_scale = nn.Parameter(torch.tensor(1.0))
        context_dim = {
            "none": 0,
            "product": embedding_dim,
            "ordered": 4 * embedding_dim,
        }[pair_context_mode]
        if pooling_mode == "pair_attention":
            self.attention_query = nn.Linear(context_dim, hidden_dim)
            self.position_score = nn.Sequential(
                nn.Linear(3, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            )
        else:
            self.attention_query = None
            self.position_score = None
        pooled_dim = (
            hidden_dim * self.pool_bins
            if pooling_mode == "pyramid"
            else hidden_dim
        )
        self.residual_head = nn.Sequential(
            nn.Linear(pooled_dim + context_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.composite_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def _pair_context(
        self,
        *,
        pair_embedding: torch.Tensor | None,
        left_embedding: torch.Tensor | None,
        right_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.pair_context_mode == "none":
            reference = pair_embedding
            if reference is None:
                reference = left_embedding
            if reference is None:
                reference = right_embedding
            if reference is None:
                raise ValueError("Bridge context requires a batch-shaped embedding.")
            return reference.new_empty((reference.shape[0], 0))
        if self.pair_context_mode == "product":
            if pair_embedding is not None:
                return pair_embedding
            if left_embedding is None or right_embedding is None:
                raise ValueError("Product bridge context requires pair or left/right embeddings.")
            return left_embedding * right_embedding
        if left_embedding is None or right_embedding is None:
            raise ValueError("Ordered bridge context requires left and right embeddings.")
        return torch.cat(
            [
                left_embedding,
                right_embedding,
                left_embedding * right_embedding,
                left_embedding - right_embedding,
            ],
            dim=-1,
        )

    def forward(
        self,
        interface_tensor: torch.Tensor,
        pair_embedding: torch.Tensor | None = None,
        *,
        left_embedding: torch.Tensor | None = None,
        right_embedding: torch.Tensor | None = None,
        geometry_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pair_context = self._pair_context(
            pair_embedding=pair_embedding,
            left_embedding=left_embedding,
            right_embedding=right_embedding,
        )
        encoded = self.encoder(interface_tensor)
        if self.pooling_mode == "max":
            encoded = encoded.squeeze(-1)
            composite_encoded = encoded
        elif self.pooling_mode == "pyramid":
            composite_encoded = torch.nn.functional.adaptive_max_pool1d(
                encoded,
                1,
            ).squeeze(-1)
            encoded = torch.nn.functional.adaptive_max_pool1d(
                encoded,
                self.pool_bins,
            ).flatten(start_dim=1)
        else:
            if self.attention_query is None or self.position_score is None:
                raise RuntimeError("Pair-attention bridge modules are missing.")
            width = encoded.shape[-1]
            coordinate = torch.linspace(
                -1.0,
                1.0,
                width,
                dtype=encoded.dtype,
                device=encoded.device,
            )
            position = torch.stack(
                [
                    coordinate,
                    torch.sin(torch.pi * coordinate),
                    torch.cos(torch.pi * coordinate),
                ],
                dim=-1,
            )
            query = self.attention_query(pair_context)
            content_score = (
                encoded * query.unsqueeze(-1)
            ).sum(dim=1) / (encoded.shape[1] ** 0.5)
            attention = torch.softmax(
                content_score + self.position_score(position).squeeze(-1),
                dim=-1,
            )
            encoded = (encoded * attention.unsqueeze(1)).sum(dim=-1)
            composite_encoded = encoded
        residual = self.residual_head(
            torch.cat([encoded, pair_context], dim=-1)
        ).squeeze(-1)
        if self.geometry_conditioned:
            if self.geometry_gate is None or geometry_features is None:
                raise ValueError(
                    "Geometry-conditioned bridge requires geometry_features."
                )
            residual = (
                2.0 * torch.sigmoid(self.geometry_gate(geometry_features).squeeze(-1))
                * residual
            )
        residual = self.bridge_scale * residual
        composite_logit = self.composite_head(composite_encoded).squeeze(-1)
        return residual, composite_logit


class WindowPairResidualHead(nn.Module):
    """Supervised HP sequence branch over the complete paired-site window.

    The original Phase-2 bridge masks the exclusive anchor cores and freezes
    the monomer encoder.  That is useful for a conservative decomposition, but
    it prevents Phase 2 from correcting sequence evidence that does not
    transfer from Phase 1.  This optional branch remains an ordinary
    task-trained HP component: it uses only the one-hot window, the audited
    interface tensor, geometry, and HP TF embeddings (no foundation-model
    features).
    """

    def __init__(
        self,
        *,
        window_channels: int = 5,
        interface_channels: int = 13,
        embedding_dim: int = 32,
        geometry_dim: int = 19,
        hidden_dim: int = 64,
        kernel_size: int = 11,
        dropout_p: float = 0.1,
        use_anchor_inputs: bool = False,
        anchor_channels: int = 9,
    ):
        super().__init__()
        hidden_dim = max(int(hidden_dim), 16)
        kernel_size = max(int(kernel_size), 3)
        if kernel_size % 2 == 0:
            kernel_size += 1
        input_channels = int(window_channels) + int(interface_channels)
        self.use_anchor_inputs = bool(use_anchor_inputs)
        self.stem = nn.Sequential(
            nn.Conv1d(
                input_channels,
                hidden_dim,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        hidden_dim,
                        hidden_dim,
                        kernel_size=5,
                        dilation=dilation,
                        padding=2 * dilation,
                    ),
                    nn.GELU(),
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
                )
                for dilation in (1, 2, 4)
            ]
        )
        if self.use_anchor_inputs:
            self.anchor_encoder = nn.Sequential(
                nn.Conv1d(
                    int(anchor_channels),
                    hidden_dim,
                    kernel_size=7,
                    padding=3,
                ),
                nn.GELU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
                nn.GELU(),
                nn.AdaptiveMaxPool1d(1),
            )
            self.anchor_side_projection = nn.Sequential(
                nn.Linear(2 * hidden_dim + int(embedding_dim), hidden_dim),
                nn.GELU(),
            )
            anchor_pair_dim = 4 * hidden_dim
        else:
            self.anchor_encoder = None
            self.anchor_side_projection = None
            anchor_pair_dim = 0
        context_dim = (
            4 * int(embedding_dim)
            + int(geometry_dim)
            + anchor_pair_dim
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + context_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout_p)),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.residual_scale = nn.Parameter(torch.tensor(1.0))

    def _anchor_context(
        self,
        anchor_offsets: torch.Tensor,
        embedding: torch.Tensor,
    ) -> torch.Tensor:
        if self.anchor_encoder is None or self.anchor_side_projection is None:
            raise RuntimeError("Anchor-input modules are disabled.")
        batch, offsets, channels, width = anchor_offsets.shape
        encoded = self.anchor_encoder(
            anchor_offsets.reshape(batch * offsets, channels, width)
        ).squeeze(-1).reshape(batch, offsets, -1)
        summary = torch.cat(
            [encoded.mean(dim=1), encoded.amax(dim=1), embedding],
            dim=-1,
        )
        return self.anchor_side_projection(summary)

    def forward(
        self,
        window_sequence: torch.Tensor,
        interface_tensor: torch.Tensor,
        left_embedding: torch.Tensor,
        right_embedding: torch.Tensor,
        geometry_features: torch.Tensor,
        left_anchor_offsets: torch.Tensor | None = None,
        right_anchor_offsets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if window_sequence.shape[-1] != interface_tensor.shape[-1]:
            raise ValueError(
                "window_sequence and interface_tensor must have equal widths."
            )
        encoded = self.stem(
            torch.cat([window_sequence, interface_tensor], dim=1)
        )
        for block in self.blocks:
            encoded = torch.nn.functional.gelu(encoded + block(encoded))
        pooled = torch.cat(
            [encoded.mean(dim=-1), encoded.amax(dim=-1)],
            dim=-1,
        )
        pair_context = torch.cat(
            [
                left_embedding,
                right_embedding,
                left_embedding * right_embedding,
                left_embedding - right_embedding,
                geometry_features,
            ],
            dim=-1,
        )
        if self.use_anchor_inputs:
            if left_anchor_offsets is None or right_anchor_offsets is None:
                raise ValueError(
                    "Enabled anchor inputs require both anchor tensors."
                )
            left_anchor = self._anchor_context(
                left_anchor_offsets,
                left_embedding,
            )
            right_anchor = self._anchor_context(
                right_anchor_offsets,
                right_embedding,
            )
            pair_context = torch.cat(
                [
                    pair_context,
                    left_anchor,
                    right_anchor,
                    left_anchor * right_anchor,
                    torch.abs(left_anchor - right_anchor),
                ],
                dim=-1,
            )
        return self.residual_scale * self.head(
            torch.cat([pooled, pair_context], dim=-1)
        ).squeeze(-1)


class MonotonicChemicalPotentialHead(nn.Module):
    def __init__(self, availability_dim: int, state_dim: int, embedding_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.availability_weight = nn.Parameter(torch.zeros(availability_dim, hidden_dim))
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim + embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, availability: torch.Tensor, state_context: torch.Tensor, tf_embedding: torch.Tensor) -> torch.Tensor:
        positive_weight = torch.nn.functional.softplus(self.availability_weight)
        hidden = availability @ positive_weight + self.state_proj(torch.cat([state_context, tf_embedding], dim=-1)) + self.bias
        return self.out(torch.nn.functional.gelu(hidden)).squeeze(-1)


class StateGateHead(nn.Module):
    def __init__(
        self,
        state_dim: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        dropout_p: float = 0.1,
        correction_scale: float = 0.1,
        additive_only: bool = False,
    ):
        super().__init__()
        if float(correction_scale) <= 0.0:
            raise ValueError("correction_scale must be positive.")
        self.correction_scale = float(correction_scale)
        self.additive_only = bool(additive_only)
        self.network = nn.Sequential(
            nn.Linear(state_dim + embedding_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout_p)),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, state_context: torch.Tensor, left_embedding: torch.Tensor, right_embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pair_features = torch.cat(
            [left_embedding, right_embedding, left_embedding * right_embedding, left_embedding - right_embedding],
            dim=-1,
        )
        values = self.network(torch.cat([state_context, pair_features], dim=-1))
        gate = (
            torch.ones_like(values[:, 0])
            if self.additive_only
            else torch.sigmoid(values[:, 0]) * 2.0
        )
        correction = self.correction_scale * torch.tanh(values[:, 1])
        return gate, correction


class PartitionUsageHead(nn.Module):
    def __init__(
        self,
        state_dim: int,
        enable_signed_gain_diagnostic: bool = False,
        use_state_bias: bool = True,
    ):
        super().__init__()
        self.enable_signed_gain_diagnostic = bool(enable_signed_gain_diagnostic)
        self.use_state_bias = bool(use_state_bias)
        self.bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_z_weight = nn.Parameter(torch.tensor(0.75, dtype=torch.float32))
        self.cooperative_weight = nn.Parameter(torch.tensor(1.25, dtype=torch.float32))
        self.residual_weight = nn.Parameter(torch.tensor(0.75, dtype=torch.float32))
        self.signed_gain_weight = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.state_bias = nn.Linear(state_dim, 1)

    def forward(
        self,
        left_effective_energy: torch.Tensor,
        right_effective_energy: torch.Tensor,
        state_residual: torch.Tensor,
        state_context: torch.Tensor,
        compatibility: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        compatibility = compatibility if compatibility is not None else torch.ones_like(state_residual)
        log_z_mono = torch.log1p(torch.exp(-left_effective_energy) + torch.exp(-right_effective_energy))
        log_z_pair = torch.log(torch.exp(log_z_mono) + compatibility * torch.exp(-(left_effective_energy + right_effective_energy + state_residual)))
        cooperative_gain = log_z_pair - log_z_mono
        residual_drive = compatibility * torch.tanh(-state_residual)
        signed_pair_gain = cooperative_gain * torch.tanh(-state_residual)
        logits = (
            self.bias
            + torch.nn.functional.softplus(self.log_z_weight) * log_z_mono
            + torch.nn.functional.softplus(self.cooperative_weight) * cooperative_gain
            + torch.nn.functional.softplus(self.residual_weight) * residual_drive
            + (
                self.state_bias(state_context).squeeze(-1)
                if self.use_state_bias
                else torch.zeros_like(state_residual)
            )
        )
        if self.enable_signed_gain_diagnostic:
            logits = logits + torch.nn.functional.softplus(self.signed_gain_weight) * signed_pair_gain
        usage_probability = torch.sigmoid(logits)
        return usage_probability, log_z_mono, cooperative_gain, signed_pair_gain


@dataclass
class HelixPairOutputs:
    left_intrinsic_energy: torch.Tensor
    right_intrinsic_energy: torch.Tensor
    intrinsic_monomer_energy: torch.Tensor
    left_offset_weights: torch.Tensor
    right_offset_weights: torch.Tensor
    geometry_residual: torch.Tensor
    bridge_residual: torch.Tensor
    biochemical_residual: torch.Tensor
    gap_logits: torch.Tensor
    orientation_logits: torch.Tensor
    composite_logit: torch.Tensor
    pair_embedding: torch.Tensor
    window_pair_residual: torch.Tensor | None = None
    left_monomer_latent: torch.Tensor | None = None
    right_monomer_latent: torch.Tensor | None = None
    left_chemical_potential: torch.Tensor | None = None
    right_chemical_potential: torch.Tensor | None = None
    state_gate: torch.Tensor | None = None
    state_correction: torch.Tensor | None = None
    state_residual: torch.Tensor | None = None
    usage_probability: torch.Tensor | None = None
    monomer_free_energy: torch.Tensor | None = None
    cooperative_gain: torch.Tensor | None = None
    signed_pair_gain: torch.Tensor | None = None
    availability_only_probability: torch.Tensor | None = None


class HelixPairModel(nn.Module):
    def __init__(
        self,
        num_families: int,
        num_subfamilies: int,
        num_paralogs: int,
        num_tfs: int,
        geometry_dim: int,
        availability_dim: int,
        state_dim: int,
        sequence_channels: int = 5,
        embedding_dim: int = 32,
        rank: int = 8,
        interface_channels: int = 13,
        num_gap_bins: int = 25,
        helical_order: int = 2,
        use_hierarchy_embedding: bool = True,
        use_anchor_refinement: bool = True,
        use_geometry_head: bool = True,
        use_bridge_head: bool = True,
        use_state_gate: bool = True,
        use_partition: bool = True,
        use_availability: bool = True,
        disable_helical_basis: bool = False,
        disable_uncertainty_ensemble: bool = False,
        monomer_hidden_dim: int = 64,
        bridge_hidden_dim: int = 64,
        bridge_kernel_size: int = 7,
        bridge_pair_context_mode: str = "product",
        bridge_pooling_mode: str = "max",
        bridge_pool_bins: int = 8,
        bridge_geometry_conditioned: bool = False,
        use_window_pair_head: bool = False,
        window_pair_hidden_dim: int = 64,
        window_pair_kernel_size: int = 11,
        window_pair_dropout_p: float = 0.1,
        window_pair_use_anchor_inputs: bool = False,
        use_anchor_posterior_pair_context: bool = False,
        anchor_posterior_context_hidden_dim: int = 16,
        anchor_posterior_context_initial_gain: float = 0.1,
        anchor_posterior_context_bounded_gain: bool = False,
        anchor_posterior_context_max_gain: float = 0.25,
        use_monomer_latent_pair_context: bool = False,
        monomer_latent_context_bottleneck_dim: int = 16,
        monomer_latent_context_initial_gain: float = 0.05,
        monomer_latent_context_max_gain: float = 0.2,
        state_gate_dropout_p: float = 0.1,
        state_correction_scale: float = 0.1,
        state_gate_additive_only: bool = False,
        use_partition_state_bias: bool = True,
        enable_signed_gain_diagnostic: bool = False,
        use_shared_tf_embedding: bool = False,
    ):
        super().__init__()
        self.offsets = tuple(DEFAULT_OFFSETS)
        self.use_anchor_refinement = use_anchor_refinement
        self.use_geometry_head = use_geometry_head
        self.use_bridge_head = use_bridge_head
        self.use_window_pair_head = bool(use_window_pair_head)
        self.use_state_gate = use_state_gate
        self.use_partition = use_partition
        self.use_availability = use_availability
        self.disable_helical_basis = disable_helical_basis
        self.disable_uncertainty_ensemble = disable_uncertainty_ensemble
        self.enable_signed_gain_diagnostic = bool(enable_signed_gain_diagnostic)
        self.helical_order = int(helical_order)
        if use_shared_tf_embedding:
            self.embedding = SharedTFEmbedding(embedding_dim=embedding_dim)
        elif use_hierarchy_embedding:
            self.embedding = TFHierarchyEmbedding(
                num_families,
                num_subfamilies,
                num_paralogs,
                num_tfs,
                embedding_dim=embedding_dim,
            )
        else:
            self.embedding = FlatTFEmbedding(
                num_tfs=num_tfs,
                embedding_dim=embedding_dim,
            )
        self.monomer_head = MonomerEnergyHead(
            sequence_channels=sequence_channels,
            embedding_dim=embedding_dim,
            hidden_dim=monomer_hidden_dim,
        )
        if use_anchor_posterior_pair_context and use_monomer_latent_pair_context:
            raise ValueError(
                "Anchor-posterior and monomer-latent pair contexts are mutually exclusive."
            )
        self.anchor_posterior_context = (
            AnchorPosteriorPairContext(
                num_offsets=len(self.offsets),
                embedding_dim=embedding_dim,
                hidden_dim=anchor_posterior_context_hidden_dim,
                initial_gain=anchor_posterior_context_initial_gain,
                bounded_gain=anchor_posterior_context_bounded_gain,
                max_gain=anchor_posterior_context_max_gain,
            )
            if use_anchor_posterior_pair_context
            else None
        )
        self.monomer_latent_context = (
            MonomerLatentPairContext(
                monomer_hidden_dim=monomer_hidden_dim,
                embedding_dim=embedding_dim,
                bottleneck_dim=monomer_latent_context_bottleneck_dim,
                initial_gain=monomer_latent_context_initial_gain,
                max_gain=monomer_latent_context_max_gain,
            )
            if use_monomer_latent_pair_context
            else None
        )
        self.geometry_head = GeometryResidualHead(
            embedding_dim=embedding_dim,
            geometry_dim=geometry_dim,
            rank=rank,
            num_gap_bins=num_gap_bins,
            helical_order=helical_order,
        )
        self.bridge_head = BridgeResidualHead(
            input_channels=interface_channels,
            embedding_dim=embedding_dim,
            hidden_dim=bridge_hidden_dim,
            kernel_size=bridge_kernel_size,
            pair_context_mode=bridge_pair_context_mode,
            pooling_mode=bridge_pooling_mode,
            pool_bins=bridge_pool_bins,
            geometry_dim=geometry_dim,
            geometry_conditioned=bridge_geometry_conditioned,
        )
        self.window_pair_head = (
            WindowPairResidualHead(
                window_channels=5,
                interface_channels=interface_channels,
                embedding_dim=embedding_dim,
                geometry_dim=geometry_dim,
                hidden_dim=window_pair_hidden_dim,
                kernel_size=window_pair_kernel_size,
                dropout_p=window_pair_dropout_p,
                use_anchor_inputs=window_pair_use_anchor_inputs,
                anchor_channels=sequence_channels,
            )
            if self.use_window_pair_head
            else None
        )
        self.chemical_potential_head = MonotonicChemicalPotentialHead(
            availability_dim=availability_dim,
            state_dim=state_dim,
            embedding_dim=embedding_dim,
        )
        self.state_gate_head = StateGateHead(
            state_dim=state_dim,
            embedding_dim=embedding_dim,
            dropout_p=0.0 if disable_uncertainty_ensemble else float(state_gate_dropout_p),
            correction_scale=state_correction_scale,
            additive_only=state_gate_additive_only,
        )
        self.partition_head = PartitionUsageHead(
            state_dim=state_dim,
            enable_signed_gain_diagnostic=self.enable_signed_gain_diagnostic,
            use_state_bias=use_partition_state_bias,
        )

    def _intrinsic_energy(
        self,
        anchor_offsets: torch.Tensor,
        tf_ids: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        embedding = self.embedding(**tf_ids)
        if self.monomer_latent_context is not None:
            energy, weights, monomer_latent = self.monomer_head.forward_with_latent(
                anchor_offsets,
                embedding,
                use_anchor_refinement=self.use_anchor_refinement,
            )
        else:
            energy, weights = self.monomer_head(
                anchor_offsets,
                embedding,
                use_anchor_refinement=self.use_anchor_refinement,
            )
            monomer_latent = None
        return energy, weights, embedding, monomer_latent

    def forward(
        self,
        left_anchor_offsets: torch.Tensor,
        right_anchor_offsets: torch.Tensor,
        left_ids: dict[str, torch.Tensor],
        right_ids: dict[str, torch.Tensor],
        geometry_features: torch.Tensor,
        interface_tensor: torch.Tensor,
        window_sequence: torch.Tensor | None = None,
        availability: torch.Tensor | None = None,
        state_context: torch.Tensor | None = None,
        compatibility: torch.Tensor | None = None,
    ) -> HelixPairOutputs:
        left_intrinsic, left_weights, left_embedding, left_monomer_latent = self._intrinsic_energy(left_anchor_offsets, left_ids)
        right_intrinsic, right_weights, right_embedding, right_monomer_latent = self._intrinsic_energy(right_anchor_offsets, right_ids)
        intrinsic_monomer_energy = left_intrinsic + right_intrinsic
        pair_left_embedding = left_embedding
        pair_right_embedding = right_embedding
        if self.anchor_posterior_context is not None:
            pair_left_embedding = self.anchor_posterior_context(
                left_embedding,
                left_weights,
            )
            pair_right_embedding = self.anchor_posterior_context(
                right_embedding,
                right_weights,
            )
        elif self.monomer_latent_context is not None:
            if left_monomer_latent is None or right_monomer_latent is None:
                raise RuntimeError("Monomer-latent context requires both monomer latents.")
            pair_left_embedding = self.monomer_latent_context(
                left_embedding,
                left_monomer_latent,
            )
            pair_right_embedding = self.monomer_latent_context(
                right_embedding,
                right_monomer_latent,
            )
        geometry_input = geometry_features.clone()
        if self.disable_helical_basis:
            helical_start = 7
            helical_end = helical_start + (2 * self.helical_order)
            if geometry_input.shape[-1] >= helical_end:
                geometry_input[:, helical_start:helical_end] = 0.0
        if self.use_geometry_head:
            geometry_residual, gap_logits, orientation_logits = self.geometry_head(
                pair_left_embedding,
                pair_right_embedding,
                geometry_input,
            )
        else:
            geometry_residual = torch.zeros_like(left_intrinsic)
            gap_logits = torch.zeros(
                (left_intrinsic.shape[0], self.geometry_head.gap_classifier.out_features),
                dtype=left_intrinsic.dtype,
                device=left_intrinsic.device,
            )
            orientation_logits = torch.zeros(
                (left_intrinsic.shape[0], self.geometry_head.orientation_classifier.out_features),
                dtype=left_intrinsic.dtype,
                device=left_intrinsic.device,
            )
        if self.use_bridge_head:
            bridge_residual, composite_logit = self.bridge_head(
                interface_tensor,
                left_embedding=pair_left_embedding,
                right_embedding=pair_right_embedding,
                geometry_features=geometry_input,
            )
        else:
            bridge_residual = torch.zeros_like(geometry_residual)
            composite_logit = torch.zeros_like(geometry_residual)
        if self.use_window_pair_head:
            if self.window_pair_head is None or window_sequence is None:
                raise ValueError(
                    "Enabled window-pair head requires window_sequence."
                )
            window_pair_residual = self.window_pair_head(
                window_sequence,
                interface_tensor,
                pair_left_embedding,
                pair_right_embedding,
                geometry_input,
                left_anchor_offsets,
                right_anchor_offsets,
            )
        else:
            window_pair_residual = torch.zeros_like(geometry_residual)
        biochemical_residual = (
            geometry_residual + bridge_residual + window_pair_residual
        )
        outputs = HelixPairOutputs(
            left_intrinsic_energy=left_intrinsic,
            right_intrinsic_energy=right_intrinsic,
            intrinsic_monomer_energy=intrinsic_monomer_energy,
            left_offset_weights=left_weights,
            right_offset_weights=right_weights,
            geometry_residual=geometry_residual,
            bridge_residual=bridge_residual,
            biochemical_residual=biochemical_residual,
            gap_logits=gap_logits,
            orientation_logits=orientation_logits,
            composite_logit=composite_logit,
            pair_embedding=pair_left_embedding * pair_right_embedding,
            window_pair_residual=window_pair_residual,
            left_monomer_latent=left_monomer_latent,
            right_monomer_latent=right_monomer_latent,
        )
        if availability is None or state_context is None:
            return outputs

        if self.use_availability:
            left_chemical_potential = self.chemical_potential_head(availability, state_context, left_embedding)
            right_chemical_potential = self.chemical_potential_head(availability, state_context, right_embedding)
        else:
            left_chemical_potential = torch.zeros_like(left_intrinsic)
            right_chemical_potential = torch.zeros_like(right_intrinsic)
        left_effective_energy = left_intrinsic - left_chemical_potential
        right_effective_energy = right_intrinsic - right_chemical_potential
        availability_only_probability, monomer_free_energy, _, _ = self.partition_head(
            left_effective_energy,
            right_effective_energy,
            torch.zeros_like(biochemical_residual),
            state_context,
            compatibility=compatibility,
        )
        if self.use_state_gate:
            gate, correction = self.state_gate_head(state_context, left_embedding, right_embedding)
        else:
            gate = torch.ones_like(biochemical_residual)
            correction = torch.zeros_like(biochemical_residual)
        state_residual = gate * biochemical_residual + correction
        if self.use_partition:
            usage_probability, monomer_free_energy, cooperative_gain, signed_pair_gain = self.partition_head(
                left_effective_energy,
                right_effective_energy,
                state_residual,
                state_context,
                compatibility=compatibility,
            )
        else:
            # Without the partition head, fall back to a bounded correction on top of the
            # availability-only occupancy rather than a stronger direct energy shortcut.
            base_probability = availability_only_probability.clamp(1.0e-5, 1.0 - 1.0e-5)
            base_logit = torch.logit(base_probability)
            compatibility_term = compatibility if compatibility is not None else torch.ones_like(state_residual)
            cooperative_gain = 0.5 * compatibility_term * torch.tanh(-state_residual)
            signed_pair_gain = cooperative_gain
            usage_probability = torch.sigmoid(base_logit + cooperative_gain)
        outputs.left_chemical_potential = left_chemical_potential
        outputs.right_chemical_potential = right_chemical_potential
        outputs.state_gate = gate
        outputs.state_correction = correction
        outputs.state_residual = state_residual
        outputs.usage_probability = usage_probability
        outputs.monomer_free_energy = monomer_free_energy
        outputs.cooperative_gain = cooperative_gain
        outputs.signed_pair_gain = signed_pair_gain
        outputs.availability_only_probability = availability_only_probability
        return outputs
