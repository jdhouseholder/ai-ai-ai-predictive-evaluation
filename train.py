#!/usr/bin/env -S uv run python
"""Train the content MyModel on the flat interaction table and save weights + metadata.

Outputs: state/models/my_model.pt (best-val ckpt), model.json (shapes/hparams for
reload), lookups.json (bench-name -> idx + condition vocab; bundle metadata only).
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from interactions import EMB_DIR, Interactions, load_interactions
from my_model import MyModel
from sampling import (
    InteractionBatchIterator,
    pick_val_benchmarks,
    split_interactions,
    split_interactions_cold_benchmark,
    split_interactions_cold_item,
)

MODELS_DIR = Path("state/models")


def binary_auc(scores: Tensor, y: Tensor) -> float:
    """Mann-Whitney U AUC, O(n log n), threshold-free. Expects binary y."""
    n = scores.numel()
    n_pos = int(y.sum().item())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(scores)
    ranks = torch.empty(n, dtype=torch.float32, device=scores.device)
    ranks[order] = torch.arange(1, n + 1, dtype=torch.float32, device=scores.device)
    pos_rank_sum = ranks[y.bool()].sum().item()
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def bce_floor(y: Tensor) -> float:
    """Irreducible BCE given soft targets (H(y) averaged); subtract from val NLL."""
    eps = 1e-7
    y_safe = y.clamp(eps, 1 - eps)
    return -(y_safe * y_safe.log() + (1 - y_safe) * (1 - y_safe).log()).mean().item()


@torch.no_grad()
def evaluate(model, loader: InteractionBatchIterator, use_amp: bool = False) -> tuple[float, float, float]:
    model.eval()
    logits_all: list[Tensor] = []
    y_all: list[Tensor] = []
    for b in loader:
        with (torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()):
            logits = model(b.subj_idx, b.item_qwen, b.interaction_index, b.condition_idx, b.item_bench_idx)
        logits_all.append(logits.float())  # NLL/AUC in fp32 regardless of AMP
        y_all.append(b.y)
    logits = torch.cat(logits_all)
    y = torch.cat(y_all)
    loss = F.binary_cross_entropy_with_logits(logits, y).item()
    y_hard = (y > 0.5).float()
    acc = ((logits > 0).float() == y_hard).float().mean().item()
    auc = binary_auc(logits, y_hard)
    return loss, acc, auc


def _save_lookups(data: Interactions, models_dir: Path = MODELS_DIR) -> None:
    """Save lookups.json (bench name -> global idx, condition vocab). No subject reps:
    every subject is encoded from text at inference. model.py doesn't read this file
    (bench/condition aren't categorical inputs); kept as bundle metadata."""
    bench_to_idx = {name: i for i, name in enumerate(data.benchmark_names)}
    condition_vocab = data.condition_vocab
    (models_dir / "lookups.json").write_text(
        json.dumps(
            {"bench_to_idx": bench_to_idx, "condition_vocab": condition_vocab},
            indent=2,
        )
    )
    print(
        f"  lookups.json (benchmarks={len(bench_to_idx)} "
        f"conditions={len(condition_vocab)})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmarks", nargs="*", default=None,
        help="Benchmark names to train on (default: all of list_datasets()). "
        "The data is built on the fly from torch_measure + the embedding "
        "parquets; there is no prebuilt graph.",
    )
    parser.add_argument(
        "--models_dir", default=None,
        help="Output dir for my_model.pt/model.json/lookups.json (default "
        "state/models). Use a scratch dir for ablations so they don't clobber "
        "the deployed checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument(
        "--dropout", type=float, default=0.0,
        help="Dropout on tower + head hidden activations (regularization knob; "
        "0.0 = off, the deploy default). Eval-mode no-op, so it never affects inference.",
    )
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--feat_dim", type=int, default=256,
                        help="Content-tower bottleneck dim (Qwen 1024 -> feat_dim -> hidden_dim)")
    parser.add_argument("--n_layers", type=int, default=2,
                        help="Number of Linear layers in each content tower (>=2 keeps a GELU)")
    parser.add_argument("--head_layers", type=int, default=2,
                        help="Number of Linear layers in the ability/difficulty heads "
                        "(1 = linear IRT projection; >1 = MLP head, more cold-bench overfit risk)")
    parser.add_argument(
        "--irt_rank", type=int, default=128,
        help="Rank of the low-rank bilinear interaction term in the head",
    )
    parser.add_argument(
        "--use_bench_offset", action=argparse.BooleanOptionalAction, default=True,
        help="Add a Qwen-bench-name residual logit offset (zero-init MLP). "
        "Default ON (locked-in deploy); pass --no-use_bench_offset to ablate. "
        "Requires the _benchmarks.parquet table (run preprocess.py benchmarks).",
    )
    parser.add_argument(
        "--use_condition", action=argparse.BooleanOptionalAction, default=True,
        help="Add the Qwen-embedded per-response test_condition as a zero-init "
        "residual logit offset (the 'condresF' framed-residual; the item tower is "
        "NOT touched). Default ON (locked-in deploy); pass --no-use_condition to ablate.",
    )
    parser.add_argument(
        "--split",
        choices=["cold_item", "cold_benchmark", "edge"],
        default="cold_item",
        help="cold_item: hold out --val_frac of items. cold_benchmark: hold out "
        "benchmarks entirely (closest proxy for the ~100%%-cold-bench test set); "
        "use --holdout_bench for leave-one-bench-out. edge: random per-interaction.",
    )
    parser.add_argument(
        "--val_frac", type=float, default=0.1,
        help="Fraction held out; meaning depends on --split (items/benches/interactions).",
    )
    parser.add_argument(
        "--holdout_bench", default=None,
        help="cold_benchmark only: comma-separated benchmark NAMES to hold out "
        "entirely, overriding the random --val_frac pick (leave-one-bench-out).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument(
        "--log_every", type=int, default=0,
        help="Print per-batch progress every N batches (0 = silent within epoch)",
    )
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument(
        "--cosine", action=argparse.BooleanOptionalAction, default=True,
        help="Cosine LR annealing from --lr down to lr*0.01 over --epochs",
    )
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=False,
        help="bf16 autocast (cuda only). OFF by default: the model is tiny and "
        "launch-bound, so bf16 gives ~no speedup and adds training noise. Enable "
        "only if the towers grow a lot. Val NLL is always computed in fp32.",
    )
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=False,
        help="torch.compile the model (cuda only, dynamic shapes). One-time "
        "warmup cost, worth it for long runs / sweeps, not short ones.",
    )
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Max grad norm (0 = disable)")
    parser.add_argument(
        "--patience", type=int, default=5,
        help="Stop if val_nll hasn't improved in this many evals (0 = off)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Retrain even if state/models/my_model.pt already exists",
    )
    parser.add_argument(
        "--full", action="store_true",
        help="Train on all interactions (no val split, no early stop), for the final "
        "deploy checkpoint after hyperparams are chosen.",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir) if args.models_dir else MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / "my_model.pt"
    state_path = models_dir / "model.json"
    lookups_path = models_dir / "lookups.json"

    # Checkpoint exists but lookups.json doesn't -> rebuild the (model-free) lookups.
    if not args.force and ckpt_path.exists():
        if state_path.exists() and lookups_path.exists():
            print(f"found {ckpt_path} + artifacts, skipping (use --force to retrain)")
            return
        print(f"found {ckpt_path}; rebuilding lookups.json from data...")
        _save_lookups(load_interactions(args.benchmarks), models_dir)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} benchmarks={args.benchmarks or 'all'}")

    data: Interactions = load_interactions(args.benchmarks)  # built on the fly, no graph artifact
    # --use_bench_offset needs the bench-name Qwen table; without it data.bench_qwen
    # is None and model-build dies opaquely. Fail loud rather than silently train
    # without the offset the deploy depends on.
    if args.use_bench_offset and data.bench_qwen is None:
        raise SystemExit(
            f"--use_bench_offset set but no _benchmarks.parquet in EMBED_OUT_DIR ({EMB_DIR}). "
            "Run `preprocess.py benchmarks` first (run.sh now does this)."
        )
    interaction_index_cpu = data.interaction_index
    y_cpu = data.y
    benchmark_idx_cpu = data.item_benchmark_idx
    n_interactions = data.n_interactions
    n_benchmarks = data.n_benchmarks
    condition_idx_cpu = data.condition_idx

    if args.full:
        train_idx = torch.arange(n_interactions)
        val_idx = torch.empty(0, dtype=torch.long)
        val_floor = float("nan")
        print(f"--full: training on all {n_interactions} interactions; no val split, no early stop")
    else:
        if args.split == "cold_item":
            train_idx, val_idx = split_interactions_cold_item(
                interaction_index_cpu, data.n_items, args.val_frac, args.seed
            )
            split_detail = (
                f"items: total={data.n_items} "
                f"val={int(args.val_frac * data.n_items)}"
            )
        elif args.split == "cold_benchmark":
            bench_names = data.benchmark_names
            if args.holdout_bench:
                want = [s.strip() for s in args.holdout_bench.split(",") if s.strip()]
                name_to_idx = {n: i for i, n in enumerate(bench_names)}
                missing = [w for w in want if w not in name_to_idx]
                if missing:
                    raise SystemExit(
                        f"--holdout_bench {missing} not found; graph benchmarks: {bench_names}"
                    )
                val_benchmarks = torch.tensor(
                    [name_to_idx[w] for w in want], dtype=torch.long
                )
            else:
                val_benchmarks = pick_val_benchmarks(n_benchmarks, args.val_frac, args.seed)
            held_out = [bench_names[i] for i in val_benchmarks.tolist()]
            train_idx, val_idx = split_interactions_cold_benchmark(
                interaction_index_cpu, benchmark_idx_cpu, val_benchmarks
            )
            split_detail = (
                f"benchmarks: total={n_benchmarks} "
                f"val={len(val_benchmarks)} held_out={held_out}"
            )
        else:
            train_idx, val_idx = split_interactions(n_interactions, args.val_frac, args.seed)
            split_detail = "interactions: random per-interaction split"
        print(
            f"split={args.split}  interactions: total={n_interactions} train={len(train_idx)} "
            f"val={len(val_idx)}  {split_detail}"
        )
        val_floor = bce_floor(y_cpu[val_idx])
        print(
            f"  val NLL floor (entropy of soft labels): {val_floor:.4f}  "
            f"-- best achievable val loss"
        )

    condition_vocab = data.condition_vocab
    model = MyModel(
        n_subjects=data.n_subjects,
        item_in_dim=data.item_dim,
        subject_in_dim=data.subject_dim,
        hidden_dim=args.hidden_dim,
        feat_dim=args.feat_dim,
        n_layers=args.n_layers,
        head_layers=args.head_layers,
        irt_rank=args.irt_rank,
        dropout=args.dropout,
        subject_qwen_embs=data.subject_qwen,
        use_condition=args.use_condition,
        cond_in_dim=data.condition_qwen.shape[-1] if args.use_condition else 0,
        condition_qwen_embs=data.condition_qwen if args.use_condition else None,
        use_bench_offset=args.use_bench_offset,
        bench_in_dim=data.bench_qwen.shape[-1] if args.use_bench_offset else 0,
        bench_qwen_embs=data.bench_qwen if args.use_bench_offset else None,
    ).to(device)
    raw_model = model  # un-compiled handle: save THIS state_dict (no _orig_mod. prefix)

    use_amp = args.amp and device == "cuda"
    if args.compile and device == "cuda":
        try:
            model = torch.compile(raw_model, dynamic=True)
            print("torch.compile enabled (dynamic=True)")
        except Exception as e:  # noqa: BLE001
            print(f"torch.compile failed ({e}); falling back to eager")
            model = raw_model
    print(f"amp={use_amp} compile={args.compile and device == 'cuda'}")

    def amp_ctx():
        return torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()

    # Move the (small) full tensors to device once; the iterator only index-gathers.
    item_x = data.item_x.to(device)
    interaction_index = interaction_index_cpu.to(device)
    y = y_cpu.to(device)
    condition_idx = condition_idx_cpu.to(device)
    train_idx = train_idx.to(device)
    val_idx = val_idx.to(device)

    item_benchmark_idx_dev = (
        data.item_benchmark_idx.to(device) if args.use_bench_offset else None
    )

    def make_loader(subset: Tensor, shuffle: bool) -> InteractionBatchIterator:
        return InteractionBatchIterator(
            item_x=item_x,
            interaction_index=interaction_index,
            y=y,
            condition_idx=condition_idx,
            item_benchmark_idx=item_benchmark_idx_dev,
            interaction_subset=subset,
            batch_size=args.batch_size,
            shuffle=shuffle,
        )

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader = None if args.full else make_loader(val_idx, shuffle=False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params:,}  batch_size={args.batch_size}")
    val_batches_str = "n/a" if val_loader is None else len(val_loader)
    print(f"loader: train_batches={len(train_loader)}  val_batches={val_batches_str}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
        if args.cosine
        else None
    )
    best_val_nll = float("inf")
    best_epoch = 0
    best_val_acc = float("nan")
    best_val_auc = float("nan")
    best_train_loss = float("nan")
    bad_evals = 0
    total_secs = 0.0

    n_train_batches = len(train_loader)
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        batch_min = float("inf")
        batch_max = 0.0
        n_batches = 0
        epoch_t0 = time.time()
        for b in train_loader:
            optimizer.zero_grad()
            with amp_ctx():
                logits = model(b.subj_idx, b.item_qwen, b.interaction_index, b.condition_idx, b.item_bench_idx)
                loss = F.binary_cross_entropy_with_logits(logits, b.y)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()
            l = loss.item()
            epoch_loss += l
            batch_min = min(batch_min, l)
            batch_max = max(batch_max, l)
            n_batches += 1
            if args.log_every > 0 and n_batches % args.log_every == 0:
                elapsed = time.time() - epoch_t0
                print(
                    f"  epoch {epoch} batch {n_batches}/{n_train_batches}  "
                    f"loss={epoch_loss / n_batches:.4f}  elapsed={elapsed:.0f}s",
                    flush=True,
                )
        train_loss = epoch_loss / max(n_batches, 1)
        epoch_secs = time.time() - epoch_t0
        total_secs += epoch_secs
        if scheduler is not None:
            scheduler.step()

        if args.full:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"epoch {epoch:4d}  lr={lr_now:.2e}  "
                f"train={train_loss:.4f} (batch min/max {batch_min:.3f}/{batch_max:.3f})  "
                f"({epoch_secs:.0f}s)",
                flush=True,
            )
        elif epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            val_nll, val_acc, val_auc = evaluate(model, val_loader, use_amp=use_amp)
            lr_now = optimizer.param_groups[0]["lr"]
            if val_nll < best_val_nll:
                best_val_nll = val_nll
                best_epoch = epoch
                best_val_acc = val_acc
                best_val_auc = val_auc
                best_train_loss = train_loss
                torch.save(raw_model.state_dict(), ckpt_path)
                tag = " *"
                bad_evals = 0
            else:
                tag = ""
                bad_evals += 1
            print(
                f"epoch {epoch:4d}  lr={lr_now:.2e}  "
                f"train={train_loss:.4f} (batch min/max {batch_min:.3f}/{batch_max:.3f})  "
                f"val={val_nll:.4f}  acc={val_acc:.4f}  auc={val_auc:.4f}  "
                f"({epoch_secs:.0f}s){tag}",
                flush=True,
            )
            if args.patience > 0 and bad_evals >= args.patience:
                print(f"early stop: no val_nll improvement in {args.patience} evals")
                break

    # --full: no best-by-val tracking, save the final epoch's weights.
    if args.full:
        best_epoch = epoch
        best_train_loss = train_loss
        torch.save(raw_model.state_dict(), ckpt_path)

    state = {
        "benchmarks": args.benchmarks,
        "split": args.split,
        "val_frac": args.val_frac,
        "seed": args.seed,
        "checkpoint": str(ckpt_path),
        "n_subjects": data.n_subjects,
        "n_benchmarks": n_benchmarks,
        "item_in_dim": data.item_dim,
        "subject_in_dim": data.subject_dim,
        "hidden_dim": args.hidden_dim,
        "feat_dim": args.feat_dim,
        "n_layers": args.n_layers,
        "head_layers": args.head_layers,
        "dropout": args.dropout,
        "irt_rank": args.irt_rank,
        "use_condition": args.use_condition,
        "cond_in_dim": data.condition_qwen.shape[-1] if args.use_condition else 0,
        "use_bench_offset": args.use_bench_offset,
        "bench_in_dim": (
            data.bench_qwen.shape[-1] if args.use_bench_offset and data.bench_qwen is not None else 0
        ),
        "val_nll_floor": val_floor,
        "best_val_nll": best_val_nll,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "best_val_auc": best_val_auc,
        "best_train_loss": best_train_loss,
        "epochs_run": epoch,
        "total_secs": total_secs,
    }
    state_path.write_text(json.dumps(state, indent=2))
    print(f"saved {ckpt_path} and {state_path}")

    bar = "=" * 60
    print(f"\n{bar}")
    split_desc = "full" if args.full else f"split={args.split} val_frac={args.val_frac}"
    print(f"  benchmarks={args.benchmarks or 'all'}  {split_desc}")
    print(f"  epochs run: {epoch}/{args.epochs}  total: {total_secs:.0f}s")
    if args.full:
        print(f"  final ckpt @ epoch {best_epoch}: train NLL {best_train_loss:.4f}")
    elif best_epoch == 0:
        print("  no val improvement recorded (epochs=0 or eval never ran)")
    else:
        gap = best_val_nll - val_floor
        print(f"  best ckpt @ epoch {best_epoch}:")
        print(f"    val NLL: {best_val_nll:.4f}  (floor {val_floor:.4f}, gap +{gap:.4f})")
        print(f"    val acc: {best_val_acc:.4f}    val AUC: {best_val_auc:.4f}")
        print(f"    train NLL at best: {best_train_loss:.4f}")
    print(bar)

    _save_lookups(data, models_dir)


if __name__ == "__main__":
    main()
