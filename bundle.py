#!/usr/bin/env -S uv run python
"""Zip the submission artifacts (platform modules + trained state + requirements),
stripping comments + docstrings from the .py files. Flags a pre-migration checkpoint."""

from __future__ import annotations

import ast
import io
import json
import tokenize
import zipfile
from datetime import datetime
from pathlib import Path

# Timestamp is fixed-width big-endian, so lexicographic sort == chronological (newest last).
OUT_DIR = Path("submissions")
TIMESTAMP_FMT = "%Y%m%d-%H%M%S"
REQUIRED = [
    "requirements.txt",
    "models.txt",
    "model.py",
    "labeling.py",
    "my_model.py",
    "state/models/model.json",
    "state/models/my_model.pt",
    "state/models/lookups.json",
]


def _strip_py(src: str) -> str:
    """Drop `#` comments and module/class/function docstrings (nothing on the
    inference path reads __doc__, so removing them is safe)."""
    toks = [
        t for t in tokenize.generate_tokens(io.StringIO(src).readline)
        if t.type != tokenize.COMMENT
    ]
    tree = ast.parse(tokenize.untokenize(toks))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body.pop(0)
                if not body and not isinstance(node, ast.Module):
                    body.append(ast.Pass())
    return ast.unparse(tree) + "\n"


def main() -> None:
    missing = [p for p in REQUIRED if not Path(p).exists()]
    if missing:
        print(f"warning: missing files (skipped): {missing}")
    # Surface what's shipping + catch a stale (pre-migration) checkpoint, which
    # silently floors NLL. Content-era model.json has feat_dim and no edge_in_dim.
    meta_path = Path("state/models/model.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(
            f"  checkpoint: benchmarks={meta.get('benchmarks')} split={meta.get('split')} "
            f"best_val_nll={meta.get('best_val_nll')} feat_dim={meta.get('feat_dim')} "
            f"head_layers={meta.get('head_layers')} n_subjects={meta.get('n_subjects')} "
            f"n_benchmarks={meta.get('n_benchmarks')}"
        )
        if "feat_dim" not in meta or "edge_in_dim" in meta:
            print(
                "  WARNING: model.json looks pre-migration (missing feat_dim / has "
                "edge_in_dim); likely a stale MP-era checkpoint. Retrain with the "
                "current train.py before submitting."
            )
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / f"{datetime.now().strftime(TIMESTAMP_FMT)}.zip"
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in REQUIRED:
            path = Path(p)
            if not path.exists():
                continue
            if path.suffix == ".py":
                raw = path.read_text()
                stripped = _strip_py(raw)
                z.writestr(p, stripped)
                print(f"  + {p}  ({len(raw)} -> {len(stripped)} bytes)")
            else:
                z.write(p)
                print(f"  + {p}")
        # Optional ensemble members model.py averages over (absent for single-ckpt deploy).
        for mp in sorted(Path("state/models").glob("ensemble_*.pt")):
            z.write(str(mp))
            print(f"  + {mp}  (ensemble member)")
        # Heterogeneous (multi-embedder) members: state/models/members/<tag>/*.
        for mf in sorted(Path("state/models").glob("members/*/*")):
            if mf.is_file():
                z.write(str(mf))
                print(f"  + {mf}  (member)")
    print(f"-> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
