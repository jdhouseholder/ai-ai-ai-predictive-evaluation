#!/usr/bin/env -S uv run python
"""Offline round-simulation harness for the adaptive-labeling channel.

Mimics the platform protocol (handbook section 2) on HELD-OUT benchmarks (a
cold-bench proxy) so we can iterate the acquisition function (labeling.py) and the
label-use in predict (model.py) WITHOUT burning the ~1 scored submission/day.

Per round, per held-out bench (treated as a "data category"; the real test
stratifies by category groups, K=5 labels/category; this per-bench K is a close,
slightly-generous approximation):
  1. sample a candidate pool of (subject, item) pairs with known labels;
  2. call labeling.acquisition_function on each candidate (in pool order, so a
     stateful/diversity acquisition accumulates state as on the platform);
  3. reveal the top-K as `labeled` (dict + true "label");
  4. run model.predict(input, labeled) on the remaining (scored) items;
  5. score mean log-likelihood (higher = better, the leaderboard metric).
Also scores WITHOUT labels (predict(input)) so we read the adaptive-labeling lift.

Requires a checkpoint in state/models trained WITHOUT --holdout_benches (so the
eval benches are genuinely cold). Run on big (model.py loads Qwen + the ckpt).

    uv run local_eval.py --holdout_benches swebench rewardbench mmlupro
"""
from __future__ import annotations

import argparse
import math
import random

import numpy as np

from interactions import _to_soft
from preprocess import subject_identity_text
from torch_measure.datasets import load

_FIELDS = ("subject_content", "item_content", "benchmark", "condition")


def _bench_examples(name: str) -> list[dict]:
    """All scorable (subject, item) examples for one benchmark, as platform-style
    input dicts plus a binary "label" and the subject_id (for diagnostics)."""
    ds = load(name)
    info = ds.info if isinstance(ds.info, dict) else dict(vars(ds.info))
    rtype = info.get("response_type", "")

    subj_text: dict[str, str] = {}
    for _, r in ds.subjects.iterrows():
        sid = r.get("subject_id")
        if not isinstance(sid, str) or not sid.strip():
            continue
        aliases = r.get("raw_labels_seen")
        if isinstance(aliases, np.ndarray):
            aliases = aliases.tolist()
        subj_text[sid] = subject_identity_text(r.get("display_name"), aliases)

    item_text = {
        r["item_id"]: (r["content"] if isinstance(r["content"], str) else "")
        for _, r in ds.items.iterrows()
    }

    resp = ds.responses
    y, valid = _to_soft(resp["response"].to_numpy(dtype=np.float32), rtype)
    sids = resp["subject_id"].to_numpy()
    iids = resp["item_id"].to_numpy()
    conds = resp["test_condition"].tolist() if "test_condition" in resp else [None] * len(resp)

    out: list[dict] = []
    for i in np.nonzero(valid)[0]:
        i = int(i)
        sid, iid = sids[i], iids[i]
        if sid not in subj_text or iid not in item_text:
            continue
        c = conds[i]
        out.append(
            {
                "subject_content": subj_text[sid],
                "item_content": item_text[iid],
                "benchmark": name,
                "condition": c if isinstance(c, str) and c.strip() else "none",
                "label": int(y[i] >= 0.5),  # leaderboard scores binary pass/fail
                "_sid": sid,
            }
        )
    return out


def _ll(p: float, label: int) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p) if label == 1 else math.log(1.0 - p)


def _auc(ps: list[float], ys: list[int]) -> float:
    p = np.asarray(ps, dtype=float)
    y = np.asarray(ys, dtype=float)
    if y.min() == y.max():
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout_benches", nargs="+", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per_bench", type=int, default=150, help="candidate pool size per bench/round")
    ap.add_argument("--k", type=int, default=5, help="labels revealed per bench/round")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Import after arg-parse so --help doesn't pay the model load.
    import labeling
    import model

    # The model no longer uses the benchmark at all (it was dropped, the score
    # is purely subject x item), so a held-out bench is already scored exactly
    # like the platform's novel test benches; no routing hack needed. The
    # adaptive per-bench shift (model.py) still keys on the bench NAME.
    bench_exs = {b: _bench_examples(b) for b in args.holdout_benches}
    base_rate: dict[str, float] = {}
    for b, exs in bench_exs.items():
        pos = sum(e["label"] for e in exs)
        base_rate[b] = pos / max(len(exs), 1)
        print(f"  {b}: {len(exs)} scorable examples, base-rate {base_rate[b]:.3f}")

    raw_lls: list[float] = []
    adapt_lls: list[float] = []
    const_lls: list[float] = []  # calibrated-constant reference: predict the bench base rate
    by_pred: dict[str, list[float]] = {b: [] for b in bench_exs}
    by_y: dict[str, list[int]] = {b: [] for b in bench_exs}
    for r in range(args.rounds):
        rng = random.Random(args.seed + r)
        if hasattr(labeling, "_reset"):
            labeling._reset()  # fresh per-round state (platform uses a fresh container)
        labeled: list[dict] = []
        scored: list[dict] = []
        for b, exs in bench_exs.items():
            pool = rng.sample(exs, min(args.per_bench, len(exs)))
            scores = [labeling.acquisition_function({k: e[k] for k in _FIELDS}) for e in pool]
            order = sorted(range(len(pool)), key=lambda i: -scores[i])
            reveal = set(order[: args.k])
            for i in reveal:
                e = pool[i]
                labeled.append({**{k: e[k] for k in _FIELDS}, "label": e["label"]})
            scored.extend(pool[i] for i in range(len(pool)) if i not in reveal)

        for e in scored:
            inp = {k: e[k] for k in _FIELDS}
            p_raw = model.predict(inp)
            raw_lls.append(_ll(p_raw, e["label"]))
            adapt_lls.append(_ll(model.predict(inp, labeled), e["label"]))
            const_lls.append(_ll(base_rate[e["benchmark"]], e["label"]))
            by_pred[e["benchmark"]].append(p_raw)
            by_y[e["benchmark"]].append(e["label"])
        r_raw = np.mean(raw_lls[-len(scored):])
        r_adapt = np.mean(adapt_lls[-len(scored):])
        print(f"round {r}: scored={len(scored)} labeled={len(labeled)}  "
              f"raw_ll={r_raw:.4f}  adaptive_ll={r_adapt:.4f}  delta={r_adapt-r_raw:+.4f}")

    raw = float(np.mean(raw_lls))
    adapt = float(np.mean(adapt_lls))
    print("\n" + "=" * 60)
    print(f"MEAN over {args.rounds} rounds  ({len(raw_lls)} scored predictions)")
    print(f"  calibrated-constant (true base rate): {float(np.mean(const_lls)):+.4f}  [reference]")
    print(f"  raw (no labels):      {raw:+.4f}")
    print(f"  adaptive (25 labels): {adapt:+.4f}")
    print(f"  adaptive-labeling lift: {adapt - raw:+.4f}")
    print("=" * 60)
    print("per-bench (raw model, pooled over rounds):")
    print(f"  {'bench':14s} {'n':>5s} {'base':>5s} {'raw_ll':>8s} {'const_ll':>8s} {'auc':>5s} {'headroom':>8s}")
    for b in bench_exs:
        ps, ys = by_pred[b], by_y[b]
        if not ps:
            continue
        rll = float(np.mean([_ll(p, y) for p, y in zip(ps, ys)]))
        cll = float(np.mean([_ll(base_rate[b], y) for y in ys]))
        print(f"  {b:14s} {len(ps):5d} {base_rate[b]:.3f} {rll:+8.4f} {cll:+8.4f} {_auc(ps, ys):.3f} {cll - rll:+8.4f}")


if __name__ == "__main__":
    main()
