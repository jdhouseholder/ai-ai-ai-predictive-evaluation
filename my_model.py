#!/usr/bin/env -S uv run python
"""Content IRT scorer over (subject identity, item prompt) Qwen embeddings.

    h_s = subject_tower(subject_qwen)
    h_i = item_tower(item_qwen)
    logit = lowrank(h_s, h_i) + (ability(h_s) - difficulty(h_i)) + bias
            [+ condition_offset(cond_qwen)] [+ bench_offset(bench_qwen)]
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class MLP(nn.Module):
    """``n_layers`` Linears, GELU between consecutive layers, optional final LayerNorm.

    ``n_layers == 1`` is a bare Linear. For ``n_layers >= 2`` the inter-Linear GELU
    is load-bearing: drop it and the stack collapses to one affine map.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        n_layers: int = 2,
        layernorm: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert n_layers >= 1
        dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers)
        )
        self.ln = nn.LayerNorm(out_dim) if layernorm else None
        # Default 0.0 = no-op; eval() makes it a no-op regardless, so inference is unaffected.
        self.dropout = dropout

    def forward(self, x: Tensor) -> Tensor:
        for i, lin in enumerate(self.layers):
            x = lin(x)
            if i < len(self.layers) - 1:
                x = F.gelu(x)
                if self.dropout > 0.0:
                    x = F.dropout(x, p=self.dropout, training=self.training)
        if self.ln is not None:
            x = self.ln(x)
        return x


class MyModel(nn.Module):
    def __init__(
        self,
        n_subjects: int,
        item_in_dim: int = 1024,
        subject_in_dim: int = 1024,
        hidden_dim: int = 256,
        feat_dim: int = 256,
        n_layers: int = 2,
        head_layers: int = 2,
        irt_rank: int = 128,
        dropout: float = 0.0,
        subject_qwen_embs: Tensor | None = None,
        use_condition: bool = False,
        cond_in_dim: int = 0,
        condition_qwen_embs: Tensor | None = None,
        use_bench_offset: bool = False,
        bench_in_dim: int = 0,
        bench_qwen_embs: Tensor | None = None,
    ):
        super().__init__()
        self.use_condition = use_condition
        self.cond_in_dim = cond_in_dim if use_condition else 0

        # Content towers (item path never sees the condition).
        self.subject_tower = MLP(subject_in_dim, feat_dim, hidden_dim, n_layers, dropout=dropout)
        self.item_tower = MLP(item_in_dim, feat_dim, hidden_dim, n_layers, dropout=dropout)

        # IRT head. head_layers=1 recovers the linear-IRT projection.
        self.subject_ability = MLP(hidden_dim, hidden_dim, 1, head_layers, layernorm=False, dropout=dropout)
        self.item_difficulty = MLP(hidden_dim, hidden_dim, 1, head_layers, layernorm=False, dropout=dropout)
        # inter_v zero-init so the bilinear term is exactly 0 at start.
        self.inter_u = nn.Linear(hidden_dim, irt_rank, bias=False)
        self.inter_v = nn.Linear(hidden_dim, irt_rank, bias=False)
        nn.init.zeros_(self.inter_v.weight)
        self.bias = nn.Parameter(torch.zeros(1))
        # Condition as a zero-init residual logit offset (final layer zero-inited so
        # training starts at the exact no-condition model; item path untouched).
        if use_condition:
            self.condition_offset = MLP(
                cond_in_dim, hidden_dim, 1, head_layers, layernorm=False, dropout=dropout
            )
            nn.init.zeros_(self.condition_offset.layers[-1].weight)
            nn.init.zeros_(self.condition_offset.layers[-1].bias)

        # Bench-name-as-text residual offset; zero-init final layer so the no-bench
        # baseline is identical at start.
        self.use_bench_offset = use_bench_offset
        self.bench_in_dim = bench_in_dim if use_bench_offset else 0
        if use_bench_offset:
            self.bench_offset = MLP(
                bench_in_dim, hidden_dim, 1, head_layers, layernorm=False, dropout=dropout
            )
            nn.init.zeros_(self.bench_offset.layers[-1].weight)
            nn.init.zeros_(self.bench_offset.layers[-1].bias)

        # Subject Qwen buffer ships in the state_dict (known-index lookup at training).
        if subject_qwen_embs is None:
            subject_qwen_embs = torch.zeros(n_subjects, subject_in_dim)
        self.register_buffer("subject_qwen_embs", subject_qwen_embs)
        # Condition/bench Qwen tables registered ONLY at training (gathered per edge);
        # at inference model.py embeds the text directly, so the saved buffer is
        # dropped harmlessly by load_state_dict(strict=False).
        if use_condition and condition_qwen_embs is not None:
            self.register_buffer("condition_qwen_embs", condition_qwen_embs)
        if use_bench_offset and bench_qwen_embs is not None:
            self.register_buffer("bench_qwen_embs", bench_qwen_embs)

    # Towers: single source of truth for training AND cold inference.
    def encode_subject(self, subject_qwen_emb: Tensor) -> Tensor:
        return self.subject_tower(subject_qwen_emb)

    def encode_cold_item(self, item_qwen_emb: Tensor) -> Tensor:
        return self.item_tower(item_qwen_emb)

    def score(
        self,
        h_s: Tensor,
        h_i: Tensor,
        cond_offset: Tensor | None = None,
        bench_offset: Tensor | None = None,
    ) -> Tensor:
        # Symmetric IRT: ability/difficulty enter as a plain a-d (not sigmoid(a-d)),
        # so the logit can go negative.
        a = self.subject_ability(h_s)  # [*, 1]
        d = self.item_difficulty(h_i)  # [*, 1]
        inter = (self.inter_u(h_s) * self.inter_v(h_i)).sum(-1)
        skill = (a - d).squeeze(-1)
        logit = inter + skill + self.bias
        if cond_offset is not None:
            logit = logit + cond_offset
        if bench_offset is not None:
            logit = logit + bench_offset
        return logit

    def forward(
        self,
        subj_idx: Tensor,
        item_qwen: Tensor,
        interaction_index: Tensor,
        condition_idx: Tensor | None = None,
        item_bench_idx: Tensor | None = None,
    ) -> Tensor:
        """Training/eval forward over a minibatch of interactions.

        ``subj_idx`` [S] index into subject_qwen_embs; ``item_qwen`` [I, item_in_dim];
        ``interaction_index`` [2, E] local rows into subj_idx (0) and item rows (1).
        Returns per-interaction logits [E].
        """
        h_s = self.encode_subject(self.subject_qwen_embs[subj_idx])
        h_i = self.item_tower(item_qwen)  # item-only, per unique item
        cond_offset = None
        if self.use_condition:
            cond_e = self.condition_qwen_embs[condition_idx]            # [E, cond_in_dim]
            cond_offset = self.condition_offset(cond_e).squeeze(-1)     # [E]
        bench_offset = None
        if self.use_bench_offset and item_bench_idx is not None:
            bench_e = self.bench_qwen_embs[item_bench_idx[interaction_index[1]]]  # [E, bench_in_dim]
            bench_offset = self.bench_offset(bench_e).squeeze(-1)                  # [E]
        return self.score(
            h_s[interaction_index[0]], h_i[interaction_index[1]], cond_offset, bench_offset
        )
