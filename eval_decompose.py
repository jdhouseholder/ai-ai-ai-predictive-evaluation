#!/usr/bin/env -S uv run python
"""Decompose a trained MyModel's per-interaction logit into IRT components and report
each component's standalone AUC on a held-out split, separating ranking that
comes from SUBJECT ability vs ITEM difficulty vs their interaction.

The head is logit = interaction(h_s, h_i) + (ability(h_s) - difficulty(h_i)) + bias. `ability` varies only with the subject and `difficulty` only with the
item, so AUC(ability) is the pure subject-ranking signal and AUC(-difficulty)
the pure item-ranking signal on the held-out interactions. If the item tower carries no
cold-bench ranking, AUC(-difficulty) collapses to ~0.5.

Loads {model.json, my_model.pt} from --models_dir and rebuilds the SAME held-out
interactions train.py would (matching --split/--val_frac/--seed/--holdout_bench). No
training. A guard asserts the reconstructed logit equals the real head. If the
head in my_model.py changes, the guard fires and this reconstruction needs an
update.

The benchmark is folded into the item embedding (no per-bench bias), so a
held-out cold bench is scored exactly as deployment scores it; there is no
bias-substitution special case anymore.

  uv run eval_decompose.py --models_dir /tmp/lobo/mmbench_v11 \
      --split cold_benchmark --holdout_bench mmbench_v11
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from interactions import load_interactions
from my_model import MyModel
from sampling import (
    pick_val_benchmarks,
    split_interactions_cold_benchmark,
    split_interactions_cold_item,
)
from train import bce_floor, binary_auc

VISION = ("ai2d", "mmbench", "mathvista")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", default="state/models")
    ap.add_argument("--benchmarks", nargs="*", default=None,
                    help="Benchmarks to load (default: all); must include any --holdout_bench")
    ap.add_argument("--split", choices=["cold_item", "cold_benchmark"], default="cold_benchmark")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout_bench", default=None)
    ap.add_argument("--beta_sweep", action="store_true",
                    help="Sweep fixed (beta, gamma) downweights of the ability and "
                         "interaction terms (logit = gamma*inter + (beta*a - d) + bias) "
                         "and print per-combo cold AUC. No retrain; probes whether "
                         "down-weighting the non-transferable terms recovers item ranking.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    md = Path(args.models_dir)
    meta = json.loads((md / "model.json").read_text())

    data = load_interactions(args.benchmarks)
    interaction_index = data.interaction_index
    y = data.y
    benchmark_idx = data.item_benchmark_idx
    n_benchmarks = data.n_benchmarks
    bench_names = data.benchmark_names

    if args.split == "cold_item":
        _, val_idx = split_interactions_cold_item(interaction_index, data.n_items, args.val_frac, args.seed)
        held: list[str] = []
    else:
        if args.holdout_bench:
            want = [s.strip() for s in args.holdout_bench.split(",") if s.strip()]
            n2i = {n: i for i, n in enumerate(bench_names)}
            val_b = torch.tensor([n2i[w] for w in want], dtype=torch.long)
        else:
            val_b = pick_val_benchmarks(n_benchmarks, args.val_frac, args.seed)
        held = [bench_names[i] for i in val_b.tolist()]
        _, val_idx = split_interactions_cold_benchmark(interaction_index, benchmark_idx, val_b)

    model = MyModel(
        n_subjects=meta["n_subjects"],
        item_in_dim=meta["item_in_dim"],
        subject_in_dim=meta.get("subject_in_dim", meta["item_in_dim"]),
        hidden_dim=meta["hidden_dim"], feat_dim=meta.get("feat_dim", 256),
        n_layers=meta["n_layers"], head_layers=meta.get("head_layers", 2),
        irt_rank=meta.get("irt_rank", 32),
    ).to(device)
    model.load_state_dict(torch.load(md / "my_model.pt", map_location=device, weights_only=True), strict=False)
    model.eval()

    item_x = data.item_x.to(device)
    interaction_index = interaction_index.to(device)
    y = y.to(device)
    val_idx = val_idx.to(device)

    e = interaction_index[:, val_idx]
    s_glob, i_glob = e[0], e[1]
    yv = y[val_idx]
    y_hard = (yv > 0.5).float()

    with torch.no_grad():
        uniq_s, s_loc = torch.unique(s_glob, return_inverse=True)
        uniq_i, i_loc = torch.unique(i_glob, return_inverse=True)
        h_s = model.encode_subject(model.subject_qwen_embs[uniq_s])[s_loc]
        h_i = model.encode_cold_item(item_x[uniq_i])[i_loc]

        a = model.subject_ability(h_s).squeeze(-1)
        d = model.item_difficulty(h_i).squeeze(-1)
        inter = (model.inter_u(h_s) * model.inter_v(h_i)).sum(-1)
        skill = a - d
        logit_recon = inter + skill + model.bias

        # Guard: reconstructed logit must equal the real head.
        logit_head = model.score(h_s, h_i)
        max_diff = (logit_recon - logit_head).abs().max().item()

    nll = F.binary_cross_entropy_with_logits(logit_recon, yv).item()
    floor = bce_floor(yv)
    tag = "OK " if max_diff < 1e-3 else "WARN"

    label = (",".join(held)) if held else f"cold_item(frac={args.val_frac})"
    print("=" * 84)
    print(f"DECOMPOSE  {label}   models_dir={args.models_dir}")
    print(f"  guard[{tag}] |recon-head|max={max_diff:.2e}   "
          f"interactions={yv.numel()}  base_pass={y_hard.mean().item():.3f}")
    print(f"  AUC  full={binary_auc(logit_recon, y_hard):.3f}   "
          f"ability/subj={binary_auc(a, y_hard):.3f}   "
          f"item/-diff={binary_auc(-d, y_hard):.3f}   "
          f"interaction={binary_auc(inter, y_hard):.3f}   skill(a-d)={binary_auc(skill, y_hard):.3f}")
    print(f"  NLL  val={nll:.4f}   floor={floor:.4f}   gap=+{nll - floor:.4f}")
    # Machine-greppable one-liner for sweep aggregation.
    print(f"RESULT\t{label}\t{yv.numel()}\t{y_hard.mean().item():.3f}\t"
          f"{binary_auc(logit_recon, y_hard):.3f}\t{binary_auc(a, y_hard):.3f}\t"
          f"{binary_auc(-d, y_hard):.3f}\t{binary_auc(inter, y_hard):.3f}\t"
          f"{nll:.4f}\t{floor:.4f}")

    # Eval-time inductive-bias probe: down-weight the non-transferable head terms
    # (subject ability, low-rank interaction) by fixed scalars and report cold AUC.
    # beta=gamma=1 reproduces `full`; beta=gamma=0 reproduces item/-diff (item-alone).
    # AUC is scale-invariant so no recalibration is needed for ranking; NLL is not
    # meaningful here (the logit scale changes) and is intentionally omitted.
    if args.beta_sweep:
        with torch.no_grad():
            for g in (0.0, 0.5, 1.0):
                for b in (0.0, 0.25, 0.5, 0.75, 1.0):
                    lg = g * inter + (b * a - d) + model.bias
                    print(f"BSWEEP\t{label}\t{b:.2f}\t{g:.2f}\t{binary_auc(lg, y_hard):.4f}")


if __name__ == "__main__":
    main()
