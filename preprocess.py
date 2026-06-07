#!/usr/bin/env -S uv run python

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_measure.datasets import list_datasets, load
from transformers import AutoModel, AutoTokenizer

# Embedder + output dir env-overridable so a larger embedder embeds to a SEPARATE
# dir without clobbering existing parquets.
MODEL_NAME = os.environ.get("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
OUT_DIR = Path(os.environ.get("EMBED_OUT_DIR", "state/embeddings"))
BENCHMARKS_OUT_NAME = "_benchmarks.parquet"
SUBJECTS_OUT_NAME = "_subject_identities.parquet"
CONDITIONS_OUT_NAME = "_conditions.parquet"

MAX_LEN = 8192
MAX_BATCH_TOKENS = int(os.environ.get("MAX_BATCH_TOKENS", "16384"))  # per packed batch
MAX_BATCH_ITEMS = 256


def bench_text(name: str, description: str | None = None) -> str:
    """NL frame for the bench NAME. ``description`` is accepted but IGNORED: the
    cold-bench platform ships no descriptions, so name+desc here would skew train vs
    the name-only serve. MUST match ``model._bench_text``."""
    return f"This is the benchmark being evaluated: {name}."


def item_text(content) -> str:
    """Raw ``content`` verbatim, matches model.py's item embed."""
    return "" if content is None else str(content)


def condition_text(raw) -> str:
    """NL frame for a response's ``test_condition`` (verbatim raw value; empty/NaN ->
    "none"). MUST match ``interactions.condition_text`` and ``model._condition_text``."""
    raw = raw.strip() if isinstance(raw, str) and raw.strip() else "none"
    return f"This is the condition under which the LLM is evaluated: {raw}"


# Families matched as case-insensitive substrings; more-specific first so "llama-3"
# wins over "llama".
_FAMILY_TOKENS: list[tuple[str, tuple[str, ...]]] = [
    ("Llama 3", ("llama-3", "llama3")),
    ("Llama 2", ("llama-2", "llama2")),
    ("Llama", ("llama",)),
    ("Mixtral", ("mixtral",)),
    ("Mistral", ("mistral",)),
    ("Qwen", ("qwen",)),
    ("Phi", ("phi-", "phi2", "phi3", "phi_")),
    ("Gemma", ("gemma",)),
    ("GPT", ("gpt-", "gpt4", "gpt3", "gpt_")),
    ("Claude", ("claude",)),
    ("DeepSeek", ("deepseek",)),
    ("Yi", ("yi-",)),
    ("Falcon", ("falcon",)),
    ("Vicuna", ("vicuna",)),
    ("WizardLM", ("wizardlm", "wizard-lm")),
    ("Gemini", ("gemini",)),
    ("Command R", ("command-r", "command_r", "commandr")),
    ("StarCoder", ("starcoder",)),
    ("Code Llama", ("codellama", "code-llama")),
    ("OLMo", ("olmo",)),
    ("MPT", ("mpt-",)),
    ("Solar", ("solar-",)),
    ("Nemotron", ("nemotron",)),
    ("Granite", ("granite",)),
    ("InternLM", ("internlm",)),
    ("Baichuan", ("baichuan",)),
    ("StableLM", ("stablelm", "stable-lm")),
    ("Aya", ("aya-", "aya_")),
    ("Tulu", ("tulu",)),
    ("Zephyr", ("zephyr",)),
    ("OpenChat", ("openchat",)),
    ("Dolphin", ("dolphin",)),
    ("Orca", ("orca",)),
]

# "8x7b" (MoE) before plain "7b"; boundaries so a size token isn't a version digit
# glued to letters ("Qwen2.5-7B" -> 7B; "128k" -> none).
_SIZE_MOE_RE = re.compile(r"(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)b(?![a-z])", re.I)
_SIZE_RE = re.compile(r"(?<![a-z])(\d+(?:\.\d+)?)b(?![a-z])", re.I)

_VARIANT_TOKENS: list[tuple[str, tuple[str, ...]]] = [
    ("instruction-tuned", ("instruct", "-it", "_it", "-chat", "chat")),
    ("base", ("-base", "_base")),
]


def _parse_subject_attrs(name: str) -> tuple[str | None, str | None, str | None]:
    """(size, variant, family), each a literal substring of ``name`` or None; never
    invents an attribute not present in the string."""
    low = name.lower()
    size = variant = family = None
    m = _SIZE_MOE_RE.search(low)
    if m:
        size = f"{m.group(1)}x{m.group(2)}B-parameter"
    else:
        m = _SIZE_RE.search(low)
        if m:
            size = f"{m.group(1)}B-parameter"
    for label, toks in _VARIANT_TOKENS:
        if any(t in low for t in toks):
            variant = label
            break
    for fam, toks in _FAMILY_TOKENS:
        if any(t in low for t in toks):
            family = fam
            break
    return size, variant, family


def subject_identity_text(display_name, aliases=None) -> str:
    """NL subject description mirroring the platform's ``subject_content``. ``aliases``
    is accepted but ignored (not available at inference) to keep train/serve aligned."""
    name = (display_name or "").strip()
    if not name:
        return "This is the AI model being evaluated: unknown."
    size, variant, family = _parse_subject_attrs(name)
    mods = " ".join(x for x in (size, variant) if x)
    pieces = []
    if mods:
        art = "an" if mods[0] in "aeiou8" else "a"
        pieces.append(f"{art} {mods} model")
    elif family:
        pieces.append("a model")
    if family:
        pieces.append(f"in the {family} family")
    desc = (", " + " ".join(pieces)) if pieces else ""
    return f"This is the AI model being evaluated: {name}{desc}."


def last_token_pool(last_hidden, attention_mask):
    if (attention_mask[:, -1].sum() == attention_mask.shape[0]).item():
        return last_hidden[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    batch = torch.arange(last_hidden.shape[0], device=last_hidden.device)
    return last_hidden[batch, seq_lens]


def embed_texts(
    texts: list[str], tokenizer, model, device, max_length: int = MAX_LEN
) -> np.ndarray:
    """Embed texts in input order. Batches are packed by a TOKEN budget after sorting
    by length (bounded peak memory); pooling is masked over pads, so packing doesn't
    change results vs one-at-a-time."""
    dim = model.config.hidden_size
    n = len(texts)
    out = np.zeros((n, dim), dtype=np.float32)
    if n == 0:
        return out
    lengths = [
        len(tokenizer(t, truncation=True, max_length=max_length)["input_ids"])
        for t in texts
    ]
    order = sorted(range(n), key=lambda i: lengths[i])
    pos = done = n_batches = 0
    while pos < n:
        end, budget = pos, 0
        while end < n:
            L = lengths[order[end]]
            if end > pos and (
                budget + L > MAX_BATCH_TOKENS or end - pos >= MAX_BATCH_ITEMS
            ):
                break
            budget += L
            end += 1
        idxs = order[pos:end]
        enc = tokenizer(
            [texts[k] for k in idxs],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        pooled = last_token_pool(h, enc["attention_mask"])
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().float().numpy()
        for b, k in enumerate(idxs):
            out[k] = pooled[b]
        pos, done, n_batches = end, done + len(idxs), n_batches + 1
        if pos == n or n_batches % 25 == 0:
            print(f"    embedded {done}/{n}")
    return out


def embed_unique(texts: list[str], tokenizer, model, device) -> np.ndarray:
    """Embed only unique texts and broadcast back to input order."""
    idx, unique = pd.factorize(pd.Series(texts), sort=False)
    print(f"  unique={len(unique)} / total={len(texts)}")
    embs = embed_texts(list(unique), tokenizer, model, device)
    return embs[idx]


def write_items(
    name: str, items: pd.DataFrame, tokenizer, model, device, out_dir: Path
) -> None:
    texts = [item_text(c) for c in items["content"]]
    embs = embed_unique(texts, tokenizer, model, device)
    out = items[["item_id"]].copy()
    out["embedding"] = list(embs)
    path = out_dir / f"{name}_items.parquet"
    out.to_parquet(path)
    print(f"  -> {path} (shape={out.shape})")


def write_subject_identities(
    tokenizer, model, device, out_dir: Path, force: bool = False
) -> None:
    """Qwen-embed each subject's identity text (union of subjects across benchmarks;
    skip subjects with empty display_name / malformed subject_id)."""
    out_path = out_dir / SUBJECTS_OUT_NAME
    if not force and out_path.exists():
        print(f"=== subjects === found {out_path.name}, skipping")
        return
    rows: dict[str, dict] = {}
    for name in list_datasets():
        try:
            ds = load(name)
        except Exception:
            continue
        if ds.subjects.empty:
            continue
        for _, row in ds.subjects.iterrows():
            sid = row.get("subject_id")
            if not isinstance(sid, str) or not sid.strip():
                continue
            entry = rows.setdefault(sid, {"display_name": None, "aliases": set()})
            dn = row.get("display_name")
            if isinstance(dn, str) and dn.strip() and entry["display_name"] is None:
                entry["display_name"] = dn.strip()
            aliases = row.get("raw_labels_seen")
            if isinstance(aliases, (list, np.ndarray)):
                for a in aliases:
                    if isinstance(a, str) and a.strip():
                        entry["aliases"].add(a.strip())
    rows_complete = {sid: e for sid, e in rows.items() if e["display_name"]}
    if not rows_complete:
        print("=== subjects === no usable subjects with display_name, skipping")
        return
    sids = sorted(rows_complete.keys())
    print(f"=== subjects ({len(sids)}) ===")
    texts = [
        subject_identity_text(
            rows_complete[sid]["display_name"],
            sorted(rows_complete[sid]["aliases"]),
        )
        for sid in sids
    ]
    embs = embed_texts(texts, tokenizer, model, device)
    out = pd.DataFrame({"subject_id": sids, "embedding": list(embs)})
    out.to_parquet(out_path)
    print(f"  -> {out_path}")


def write_conditions(
    tokenizer, model, device, out_dir: Path, force: bool = False
) -> None:
    """Qwen-embed every distinct ``test_condition`` (via condition_text) into a
    name->embedding parquet. Empty conditions collapse to a single "none" row."""
    out_path = out_dir / CONDITIONS_OUT_NAME
    if not force and out_path.exists():
        print(f"=== conditions === found {out_path.name}, skipping")
        return
    keys: set[str] = set()
    for name in list_datasets():
        try:
            ds = load(name)
        except Exception:
            continue
        if ds.responses.empty or "test_condition" not in ds.responses:
            continue
        for raw in ds.responses["test_condition"]:
            keys.add(condition_text(raw))
    keys.add("none")
    conditions = sorted(keys)
    print(f"=== conditions ({len(conditions)}) ===")
    embs = embed_texts(conditions, tokenizer, model, device)
    out = pd.DataFrame({"condition": conditions, "embedding": list(embs)})
    out.to_parquet(out_path)
    print(f"  -> {out_path} (shape={out.shape})")


def write_benchmarks(
    tokenizer, model, device, out_dir: Path, force: bool = False
) -> None:
    out_path = out_dir / BENCHMARKS_OUT_NAME
    if not force and out_path.exists():
        print(f"=== benchmarks === found {out_path.name}, skipping")
        return
    names = list_datasets()
    print(f"=== benchmarks ({len(names)}) ===")
    # Name-only (see bench_text): descriptions deliberately NOT embedded (train/serve skew).
    texts = [bench_text(n) for n in names]
    embs = embed_texts(texts, tokenizer, model, device)
    out = pd.DataFrame({"benchmark": names, "embedding": list(embs)})
    out.to_parquet(out_path)
    print(f"  -> {out_path}")


def process_dataset(
    name: str, tokenizer, model, device, out_dir: Path, force: bool = False
) -> None:
    items_path = out_dir / f"{name}_items.parquet"
    if not force and items_path.exists():
        print(f"=== {name} === found {items_path.name}, skipping (use --force to redo)")
        return
    print(f"=== {name} ===")
    ds = load(name)
    if ds.items.empty:
        print("  no items, skipping")
        return
    print(f"  items={len(ds.items)} responses={len(ds.responses)}")
    write_items(name, ds.items, tokenizer, model, device, out_dir)


def _select_benchmarks(requested: list[str] | None) -> list[str]:
    available = list_datasets()
    if not requested:
        return available
    unknown = [n for n in requested if n not in available]
    if unknown:
        raise SystemExit(f"unknown benchmarks: {unknown}; available: {available}")
    return requested


# Embedders whose modeling code lives in the HF repo (lowercase). ONLY these get
# trust_remote_code=True; each also needs its literal repo ID in models.txt or the
# platform rejects with [PAIEC-HF-REMOTE-CODE]. Stock embedders (Qwen3, BERT, e5) stay out.
_NEEDS_REMOTE_CODE = {
    "nvidia/llama-embed-nemotron-8b",
    "novasearch/stella_en_1.5b_v5",
}


def _load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32  # bf16 on GPU; fp32 on CPU
    print(f"Loading {MODEL_NAME} on {device} ({dtype})")
    trc = MODEL_NAME.lower() in _NEEDS_REMOTE_CODE
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left", trust_remote_code=trc)
    model = AutoModel.from_pretrained(MODEL_NAME, torch_dtype=dtype, trust_remote_code=trc).to(device).eval()
    return tokenizer, model, device


def cmd_items(args) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model, device = _load_model()
    for name in _select_benchmarks(args.benchmarks):
        process_dataset(name, tokenizer, model, device, OUT_DIR, force=args.force)


def cmd_benchmarks(args) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model, device = _load_model()
    write_benchmarks(tokenizer, model, device, OUT_DIR, force=args.force)


def cmd_subjects(args) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model, device = _load_model()
    write_subject_identities(tokenizer, model, device, OUT_DIR, force=args.force)


def cmd_conditions(args) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model, device = _load_model()
    write_conditions(tokenizer, model, device, OUT_DIR, force=args.force)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_items = sub.add_parser("items", help="Embed item prompts")
    p_items.add_argument(
        "--benchmarks",
        nargs="*",
        default=None,
        help="Benchmark names to embed; default = all from list_datasets()",
    )
    p_items.add_argument(
        "--force",
        action="store_true",
        help="Re-embed even if output parquets already exist",
    )
    p_items.set_defaults(func=cmd_items)

    p_bench = sub.add_parser("benchmarks", help="Embed benchmark names + descriptions")
    p_bench.add_argument(
        "--force",
        action="store_true",
        help="Re-embed even if output parquet already exists",
    )
    p_bench.set_defaults(func=cmd_benchmarks)

    p_subj = sub.add_parser("subjects", help="Embed subject display_names + aliases")
    p_subj.add_argument(
        "--force",
        action="store_true",
        help="Re-embed even if output parquet already exists",
    )
    p_subj.set_defaults(func=cmd_subjects)

    p_cond = sub.add_parser("conditions", help="Embed distinct test_condition strings")
    p_cond.add_argument(
        "--force",
        action="store_true",
        help="Re-embed even if output parquet already exists",
    )
    p_cond.set_defaults(func=cmd_conditions)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
