#!/usr/bin/env -S uv run python
"""Flat in-memory dataset for the content IRT model (no graph, no PyG).

A table of ``(subject, item, benchmark, condition) -> soft success`` rows plus the
Qwen content embeddings, built on the fly from ``torch_measure`` responses + the
cached ``state/embeddings/`` parquets. ``y`` is fractional success in [0, 1] via
``_to_soft``; rows with NaN / unhandled response_type are dropped. Benchmark
indices are GLOBAL over ``list_datasets()``.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch_measure.datasets import list_datasets, load

# Env-overridable (matches preprocess.py's EMBED_OUT_DIR) so a retrain can switch
# embedders by pointing at a different parquet dir.
EMB_DIR = Path(os.environ.get("EMBED_OUT_DIR", "state/embeddings"))
SUBJECTS_EMB_PATH = EMB_DIR / "_subject_identities.parquet"
CONDITIONS_EMB_PATH = EMB_DIR / "_conditions.parquet"
BENCHMARKS_EMB_PATH = EMB_DIR / "_benchmarks.parquet"
QWEN_DEFAULT_DIM = 1024

# response_types _to_soft maps by clipping into [0, 1]. Anything else (plus
# likert_N N>1 and error_presence, below) -> all-invalid -> that bench is dropped.
_CLIP_RESPONSE_TYPES = (
    "binary",
    "fraction",
    "mixed",
    "win_rate",
    "continuous_bounded",
)


def _response_type_handled(response_type: str) -> bool:
    if response_type in _CLIP_RESPONSE_TYPES or response_type == "error_presence":
        return True
    if response_type.startswith("likert_"):
        try:
            return int(response_type.split("_")[1]) > 1
        except (ValueError, IndexError):
            return False
    return False


def _to_soft(values: np.ndarray, response_type: str) -> tuple[np.ndarray, np.ndarray]:
    """Map raw responses to fractional success in [0, 1]. Returns (y, valid).

    clip [0,1] for the clip types; likert_N (1..N) -> [0,1]; error_presence inverted
    (success = no error); unknown response_types -> all-False valid.
    """
    valid = ~np.isnan(values)
    out = np.zeros_like(values, dtype=np.float32)
    if response_type in _CLIP_RESPONSE_TYPES:
        out[valid] = np.clip(values[valid], 0.0, 1.0)
        return out, valid
    if response_type.startswith("likert_"):
        try:
            n = int(response_type.split("_")[1])
        except ValueError:
            return out, np.zeros_like(valid)
        if n <= 1:
            return out, np.zeros_like(valid)
        out[valid] = np.clip((values[valid] - 1.0) / (n - 1), 0.0, 1.0)
        return out, valid
    if response_type == "error_presence":
        out[valid] = 1.0 - np.clip(values[valid], 0.0, 1.0)
        return out, valid
    return out, np.zeros_like(valid)


def _canon_condition(s) -> str:
    # MUST match model.py:_canon on `condition` so train vocab + inference indices agree.
    if s is None:
        return "unknown"
    if isinstance(s, float) and np.isnan(s):
        return "unknown"
    text = "".join(c for c in str(s).lower() if c.isalnum())
    return text or "unknown"


def condition_text(raw) -> str:
    # MUST match preprocess.condition_text and model._condition_text (empty/NaN -> "none").
    raw = raw.strip() if isinstance(raw, str) and raw.strip() else "none"
    return f"This is the condition under which the LLM is evaluated: {raw}"


def _build_condition_idx(raw: list) -> tuple[Tensor, list[str]]:
    # (per-interaction idx, sorted text vocab); vocab strings are what preprocess embeds.
    texts = [condition_text(c) for c in raw]
    vocab = sorted(set(texts))
    v2i = {v: i for i, v in enumerate(vocab)}
    idx = np.array([v2i[t] for t in texts], dtype=np.int64)
    return torch.from_numpy(idx), vocab


def _emb_lookup(path: Path, key_col: str) -> dict[str, np.ndarray]:
    # {key -> embedding} from a [key_col, 'embedding'] parquet; {} if absent.
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    return {
        row[key_col]: np.asarray(row["embedding"], dtype=np.float32)
        for _, row in df.iterrows()
    }


def _stack_in_order(
    keys: list[str], lookup: dict[str, np.ndarray], what: str
) -> Tensor:
    # Stack embeddings for keys in order; zero rows for missing keys (warn).
    if not lookup:
        print(
            f"warning: no {what} embeddings found, using zeros. "
            f"Run the matching `preprocess.py` step first."
        )
        return torch.zeros(len(keys), QWEN_DEFAULT_DIM, dtype=torch.float32)
    dim = len(next(iter(lookup.values())))
    out = np.zeros((len(keys), dim), dtype=np.float32)
    missing = 0
    for i, k in enumerate(keys):
        v = lookup.get(k)
        if v is not None:
            out[i] = v
        else:
            missing += 1
    if missing:
        print(f"warning: {what} embedding missing for {missing}/{len(keys)} keys")
    return torch.from_numpy(out)


@dataclass
class _Slice:
    name: str
    subject_ids: list[str]
    item_ids: list[str]
    item_x: np.ndarray             # [n_items, D]
    interactions_local: np.ndarray        # [2, E] (local subject_idx, local item_idx)
    y: np.ndarray                  # [E] soft success in [0, 1]
    trial: np.ndarray              # [E]
    test_condition: list           # [E]


def _build_slice(name: str, emb_dir: Path) -> _Slice | None:
    items_emb_path = emb_dir / f"{name}_items.parquet"
    if not items_emb_path.exists():
        print(f"=== {name} === missing {items_emb_path.name}, skipping")
        return None

    ds = load(name)
    items_emb = (
        pd.read_parquet(items_emb_path).drop_duplicates("item_id").reset_index(drop=True)
    )
    item_ids = items_emb["item_id"].tolist()
    item_to_idx = {it: i for i, it in enumerate(item_ids)}
    item_x = np.stack(
        [np.asarray(e, dtype=np.float32) for e in items_emb["embedding"]], axis=0
    )

    subject_ids = sorted(ds.responses["subject_id"].unique().tolist())
    subj_to_idx = {s: i for i, s in enumerate(subject_ids)}

    # Responses whose item_id isn't in the embedded parquet can't be featurized; count them.
    n_resp_total = len(ds.responses)
    resp = ds.responses[ds.responses["item_id"].isin(item_to_idx)].reset_index(drop=True)
    n_missing_item = n_resp_total - len(resp)

    src = np.fromiter(
        (subj_to_idx[s] for s in resp["subject_id"]), dtype=np.int64, count=len(resp)
    )
    dst = np.fromiter(
        (item_to_idx[i] for i in resp["item_id"]), dtype=np.int64, count=len(resp)
    )
    interactions_local = np.stack([src, dst], axis=0)

    response_type = ds.info.get("response_type", "")
    y, valid = _to_soft(resp["response"].to_numpy(dtype=np.float32), response_type)
    trial = resp["trial"].fillna(0).to_numpy(dtype=np.int64)
    test_condition = resp["test_condition"].tolist()

    n_dropped = int((~valid).sum())
    if n_dropped:
        interactions_local = interactions_local[:, valid]
        y = y[valid]
        trial = trial[valid]
        test_condition = [tc for tc, v in zip(test_condition, valid) if v]

    if not _response_type_handled(response_type):
        print(
            f"  warning: unhandled response_type {response_type!r}, all "
            f"{len(resp)} interactions for {name!r} dropped (items kept)"
        )
    print(
        f"  subjects={len(subject_ids)} items={len(item_ids)} "
        f"interactions={int(valid.sum())} (dropped {n_dropped} bad, {n_missing_item} no-item) "
        f"response_type={response_type!r}"
    )
    return _Slice(
        name=name,
        subject_ids=subject_ids,
        item_ids=item_ids,
        item_x=item_x,
        interactions_local=interactions_local,
        y=y,
        trial=trial,
        test_condition=test_condition,
    )


@dataclass
class Interactions:
    """Flat content-IRT dataset: interactions + endpoint Qwen embeddings. Subjects
    unioned across benchmarks; items concatenated; bench indices global."""

    # interactions (E,)
    interaction_index: Tensor          # [2, E] global (subject idx, item idx)
    y: Tensor                   # [E] soft success in [0, 1]
    condition_idx: Tensor       # [E] index into condition_vocab
    trial: Tensor               # [E]
    # items (n_items,)
    item_x: Tensor              # [n_items, D] Qwen prompt embedding
    item_benchmark_idx: Tensor  # [n_items] global benchmark index
    item_id: list[str]
    benchmark_id: list[str]     # per-item benchmark name
    # subjects (n_subjects,)
    subject_qwen: Tensor        # [n_subjects, D] Qwen identity embedding (tower)
    subject_id: list[str]
    benchmark_names: list[str]  # == list_datasets()
    # condition vocab + Qwen table; condition_idx indexes into both.
    condition_vocab: list[str]
    condition_qwen: Tensor      # [n_conditions, D]
    # Bench Qwen table [n_benchmarks, D], aligned with benchmark_names. Present only
    # when preprocess.py benchmarks was run; None otherwise (--use_bench_offset errors).
    bench_qwen: Tensor | None = None

    @property
    def n_interactions(self) -> int:
        return self.interaction_index.shape[1]

    @property
    def n_items(self) -> int:
        return len(self.item_id)

    @property
    def n_subjects(self) -> int:
        return len(self.subject_id)

    @property
    def n_benchmarks(self) -> int:
        return len(self.benchmark_names)

    @property
    def item_dim(self) -> int:
        return self.item_x.shape[-1]

    @property
    def subject_dim(self) -> int:
        return self.subject_qwen.shape[-1]


def load_interactions(benchmarks: list[str] | None = None, emb_dir: Path = EMB_DIR) -> Interactions:
    """Build the flat Interactions from torch_measure + cached embeddings.
    ``benchmarks`` selects a subset (default all); bench indices stay global."""
    all_benchmarks = list_datasets()
    bench_global_idx = {name: i for i, name in enumerate(all_benchmarks)}
    target = benchmarks if benchmarks is not None else all_benchmarks
    unknown = [n for n in target if n not in bench_global_idx]
    if unknown:
        raise SystemExit(f"unknown benchmarks: {unknown}; available: {all_benchmarks}")

    slices = [s for s in (_build_slice(n, emb_dir) for n in target) if s is not None]
    if not slices:
        raise SystemExit("no benchmarks produced a slice; run preprocess.py first")

    # Union subjects across benchmarks (sorted) -> global index.
    all_subjects = sorted({sid for s in slices for sid in s.subject_ids})
    global_sidx = {sid: i for i, sid in enumerate(all_subjects)}

    item_x_parts: list[np.ndarray] = []
    item_ids: list[str] = []
    item_benchmarks: list[str] = []
    interaction_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    trial_parts: list[np.ndarray] = []
    condition_all: list = []

    item_off = 0
    for s in slices:
        item_x_parts.append(s.item_x)
        item_ids.extend(s.item_ids)
        item_benchmarks.extend([s.name] * len(s.item_ids))

        l2g_subj = np.array([global_sidx[sid] for sid in s.subject_ids], dtype=np.int64)
        remapped = np.stack(
            [l2g_subj[s.interactions_local[0]], s.interactions_local[1] + item_off], axis=0
        )
        interaction_parts.append(remapped)
        y_parts.append(s.y)
        trial_parts.append(s.trial)
        condition_all.extend(s.test_condition)
        item_off += len(s.item_ids)

    item_x = torch.from_numpy(np.concatenate(item_x_parts, axis=0))
    interaction_index = torch.from_numpy(np.concatenate(interaction_parts, axis=1))
    y = torch.from_numpy(np.concatenate(y_parts))
    trial = torch.from_numpy(np.concatenate(trial_parts))
    item_benchmark_idx = torch.tensor(
        [bench_global_idx[b] for b in item_benchmarks], dtype=torch.long
    )
    condition_idx, condition_vocab = _build_condition_idx(condition_all)
    condition_qwen = _stack_in_order(
        condition_vocab, _emb_lookup(CONDITIONS_EMB_PATH, "condition"), "condition"
    )

    subject_qwen = _stack_in_order(
        all_subjects, _emb_lookup(SUBJECTS_EMB_PATH, "subject_id"), "subject identity"
    )
    # Bench Qwen table present when preprocess.py benchmarks has run; else None.
    bench_qwen = None
    if BENCHMARKS_EMB_PATH.exists():
        bench_qwen = _stack_in_order(
            all_benchmarks, _emb_lookup(BENCHMARKS_EMB_PATH, "benchmark"), "benchmark"
        )

    print(
        f"=== data === subjects={len(all_subjects)} items={len(item_ids)} "
        f"interactions={interaction_index.shape[1]} benchmarks={len(target)}/{len(all_benchmarks)} "
        f"conditions={len(condition_vocab)}"
        f"{' bench_qwen=yes' if bench_qwen is not None else ''}"
    )
    return Interactions(
        interaction_index=interaction_index,
        y=y,
        condition_idx=condition_idx,
        trial=trial,
        item_x=item_x,
        item_benchmark_idx=item_benchmark_idx,
        item_id=item_ids,
        benchmark_id=item_benchmarks,
        subject_qwen=subject_qwen,
        subject_id=all_subjects,
        benchmark_names=all_benchmarks,
        condition_vocab=condition_vocab,
        condition_qwen=condition_qwen,
        bench_qwen=bench_qwen,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build + summarize the flat dataset")
    parser.add_argument("--benchmarks", nargs="*", default=None)
    args = parser.parse_args()
    d = load_interactions(args.benchmarks)
    print(
        f"\nData: interactions={d.n_interactions} items={d.n_items} subjects={d.n_subjects} "
        f"benchmarks={d.n_benchmarks}\n"
        f"  item_x={tuple(d.item_x.shape)} subject_qwen={tuple(d.subject_qwen.shape)}\n"
        f"  y in [{d.y.min():.3f}, {d.y.max():.3f}] mean={d.y.mean():.3f}\n"
        f"  condition_vocab[:6]={d.condition_vocab[:6]}"
    )


if __name__ == "__main__":
    main()
