"""Interaction splitting + index-gather minibatching (no graph, no neighbor sampler)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


def split_interactions(n_interactions: int, val_frac: float, seed: int) -> tuple[Tensor, Tensor]:
    """Random per-interaction (warm) split."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_interactions, generator=g)
    n_val = int(val_frac * n_interactions)
    return perm[n_val:], perm[:n_val]


def split_interactions_cold_item(
    interaction_index: Tensor, n_items: int, val_frac: float, seed: int
) -> tuple[Tensor, Tensor]:
    """Cold-item split: hold out ``val_frac`` of items; every incident edge is a val edge."""
    g = torch.Generator().manual_seed(seed)
    item_perm = torch.randperm(n_items, generator=g)
    n_val_items = int(val_frac * n_items)
    val_items = item_perm[:n_val_items]
    val_mask = torch.isin(interaction_index[1], val_items)
    return (
        (~val_mask).nonzero(as_tuple=True)[0],
        val_mask.nonzero(as_tuple=True)[0],
    )


def split_interactions_cold_benchmark(
    interaction_index: Tensor,
    item_benchmark_idx: Tensor,
    val_benchmarks: Tensor,
) -> tuple[Tensor, Tensor]:
    """Cold-benchmark split: hold out whole benchmarks (the test-set proxy). Every
    edge whose item is in a held-out bench is a val edge. ``val_benchmarks`` is a
    LongTensor of bench indices (see ``pick_val_benchmarks`` / ``--holdout_bench``)."""
    val_item_mask = torch.isin(item_benchmark_idx, val_benchmarks)
    val_interaction_mask = val_item_mask[interaction_index[1]]
    return (
        (~val_interaction_mask).nonzero(as_tuple=True)[0],
        val_interaction_mask.nonzero(as_tuple=True)[0],
    )


def pick_val_benchmarks(n_benchmarks: int, val_frac: float, seed: int) -> Tensor:
    """Random bench holdout; picks at least 1 so val is never empty."""
    n_val = max(1, int(round(val_frac * n_benchmarks)))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_benchmarks, generator=g)
    return perm[:n_val]


@dataclass
class InteractionBatch:
    """One minibatch, deduplicated to the nodes it touches. ``subj_idx`` are GLOBAL
    subject ids; ``interaction_index`` rows index into subj_idx / the item rows."""

    subj_idx: Tensor        # [S]
    item_qwen: Tensor       # [I, item_in_dim]
    interaction_index: Tensor      # [2, E] local
    y: Tensor               # [E]
    condition_idx: Tensor | None  # [E] or None
    item_bench_idx: Tensor | None = None  # [I] global bench idx per unique item (bench_offset)


class InteractionBatchIterator:
    """Yields InteractionBatch minibatches over a subset of interactions. Holds the
    full-graph tensors (already on device) and only index-gathers per batch."""

    def __init__(
        self,
        *,
        item_x: Tensor,
        interaction_index: Tensor,
        y: Tensor,
        interaction_subset: Tensor,
        batch_size: int,
        shuffle: bool,
        condition_idx: Tensor | None = None,
        item_benchmark_idx: Tensor | None = None,
    ):
        self.item_x = item_x
        self.interaction_index = interaction_index
        self.y = y
        self.condition_idx = condition_idx
        self.item_benchmark_idx = item_benchmark_idx
        self.interaction_subset = interaction_subset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        n = self.interaction_subset.numel()
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = self.interaction_subset.numel()
        device = self.interaction_subset.device
        order = (
            torch.randperm(n, device=device)
            if self.shuffle
            else torch.arange(n, device=device)
        )
        sub = self.interaction_subset[order]
        for i in range(0, n, self.batch_size):
            eids = sub[i : i + self.batch_size]
            e = self.interaction_index[:, eids]
            uniq_subj, inv_subj = torch.unique(e[0], return_inverse=True)
            uniq_item, inv_item = torch.unique(e[1], return_inverse=True)
            yield InteractionBatch(
                subj_idx=uniq_subj,
                item_qwen=self.item_x[uniq_item],
                interaction_index=torch.stack([inv_subj, inv_item]),
                y=self.y[eids],
                condition_idx=(
                    self.condition_idx[eids] if self.condition_idx is not None else None
                ),
                item_bench_idx=(
                    self.item_benchmark_idx[uniq_item]
                    if self.item_benchmark_idx is not None
                    else None
                ),
            )
