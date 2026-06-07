"""Platform inference for cold items: predict(input, labeled) -> pass probability.

The item is Qwen-embedded at call time and scored by the trained content IRT
(subject identity + item prompt, + condition/bench-name residuals when the
checkpoint uses them). ``labeled`` (<=25/round) drives a per-bench ``cal``
correction. The subject is content-based (Qwen-embedded description, no lookup).
"""

from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from my_model import MyModel

# predict = sigmoid(logit / T); primary calibration lever, tuned live per
# embedder/arch (offline fits underestimate ~2x). Deploy: variant_noens_T2p95.
# Env-overridable; platform ignores env.
_COLD_SUBJECT_TEMP = float(os.environ.get("COLD_TEMP", "2.95"))
# Sentinel return values double as the leaderboard diagnostic channel (no stderr):
#   0.5  DEFAULT_PROBABILITY: malformed input -> per-item NLL -log(2).
#   0.42 CRASH_FALLBACK: predict() raised / non-finite -> avg ~-0.706, distinct from 0.5.
CRASH_FALLBACK = 0.42

# Anchor on this file, not cwd: the platform may import with a different cwd, and
# a wrong "state/models" makes _load raise -> every predict() returns 0.5.
MODELS_DIR = Path(os.environ.get("MODELS_DIR") or (Path(__file__).resolve().parent / "state" / "models"))
QWEN_MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen3-Embedding-8B")
QWEN_MAX_LEN = 8192  # MUST match preprocess.py:MAX_LEN (train/serve embedding parity)
DEFAULT_PROBABILITY = 0.5

# "cal" = per-category (bench-keyed), labeled-only blend of the model prob toward
# the revealed base rate. No global fallback (it floored us live). Modes: "none" | "cal".
_CORRECTION_MODE = os.environ.get("CORRECTION_MODE", "cal")
_CAL_N0 = float(os.environ.get("CAL_N0", "4.0"))  # base-rate-blend shrinkage pseudo-count
# Per-round cache keyed by id(labeled): value is (round_global_T, {category -> correction}).
# Content-hash keying aliased distinct rounds (-0.04 live), keep id-keyed.
_CORRECTION_CACHE: dict[int, tuple[float, dict[str, dict]]] = {}


def _canon(s: str) -> str:
    # Strip non-alphanumeric + lowercase so "GPT-4"/"gpt 4"/"GPT4" all map to "gpt4".
    return "".join(c for c in s.lower() if c.isalnum())


def _last_token_pool(last_hidden: Tensor, attention_mask: Tensor) -> Tensor:
    if (attention_mask[:, -1].sum() == attention_mask.shape[0]).item():
        return last_hidden[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    batch = torch.arange(last_hidden.shape[0], device=last_hidden.device)
    return last_hidden[batch, seq_lens]


_EMBEDDER_BY_DIM = {
    4096: "Qwen/Qwen3-Embedding-8B",
    2560: "Qwen/Qwen3-Embedding-4B",
    1024: "Qwen/Qwen3-Embedding-0.6B",
}


def _embedder_for(item_in_dim: int) -> str:
    # Infer a member's embedder from its input dim (heterogeneous-ensemble routing).
    return _EMBEDDER_BY_DIM.get(item_in_dim, QWEN_MODEL_NAME)


def _build_member(meta: dict, ckpt, device: str) -> MyModel:
    net = MyModel(
        n_subjects=meta["n_subjects"], item_in_dim=meta["item_in_dim"],
        subject_in_dim=meta.get("subject_in_dim", meta["item_in_dim"]),
        hidden_dim=meta["hidden_dim"], feat_dim=meta.get("feat_dim", 256),
        n_layers=meta["n_layers"], head_layers=meta.get("head_layers", 2),
        irt_rank=meta.get("irt_rank", 32), use_condition=meta.get("use_condition", False),
        cond_in_dim=meta.get("cond_in_dim", 0),
        use_bench_offset=meta.get("use_bench_offset", False),
        bench_in_dim=meta.get("bench_in_dim", 0),
    ).to(device)
    # strict=False: the shipped ckpt drops the big unused Qwen buffers.
    net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=False)
    net.eval()
    return net


def _load() -> dict:
    """Build primary + optional ensemble members and load each member's embedder.

    Members (both optional; absent => single-ckpt deploy):
      - state/models/ensemble_*.pt   homogeneous (primary's arch + embedder).
      - state/models/members/<tag>/  heterogeneous ({model.json, my_model.pt}; its
        embedder is inferred from item_in_dim, so an 8B+4B+0.6B ensemble loads all three).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoModel, AutoTokenizer

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    meta = json.loads((MODELS_DIR / "model.json").read_text())
    model = _build_member(meta, MODELS_DIR / "my_model.pt", device)
    members = [(model, (meta.get("embedder") or _embedder_for(meta["item_in_dim"])))]
    for mp in sorted(MODELS_DIR.glob("ensemble_*.pt")):
        members.append((_build_member(meta, mp, device), (meta.get("embedder") or _embedder_for(meta["item_in_dim"]))))
    mdir = MODELS_DIR / "members"
    if mdir.is_dir():
        for md in sorted(p for p in mdir.iterdir() if p.is_dir()):
            m2 = json.loads((md / "model.json").read_text())
            members.append((_build_member(m2, md / "my_model.pt", device), (m2.get("embedder") or _embedder_for(m2["item_in_dim"]))))

    # Load each distinct embedder once. NO trust_remote_code kwarg: the platform's
    # [PAIEC-HF-REMOTE-CODE] static check rejects from_pretrained called with it on a
    # non-literal model name (we loop over `ename`). Qwen3 is stock transformers.
    embedders: dict[str, tuple] = {}
    for _, ename in members:
        if ename not in embedders:
            tok = AutoTokenizer.from_pretrained(ename, padding_side="left")
            qw = AutoModel.from_pretrained(ename, torch_dtype=dtype).to(device).eval()
            embedders[ename] = (tok, qw)
    pe = members[0][1]  # primary embedder
    return {
        "device": device,
        "model": model,
        "members": members,
        "embedders": embedders,
        "tokenizer": embedders[pe][0],
        "qwen": embedders[pe][1],
    }


# Module-scope load (paid once at import). NOT wrapped in try/except on purpose: a
# load failure should crash to a FAILED submission, not silently return 0.5 forever.
_S: dict = _load()


def _condition_text(raw) -> str:
    # MUST match preprocess.condition_text / interactions.condition_text.
    raw = raw.strip() if isinstance(raw, str) and raw.strip() else "none"
    return f"This is the condition under which the LLM is evaluated: {raw}"


def _bench_text(raw) -> str:
    # MUST match preprocess.bench_text (name-only, descriptions aren't shipped at inference).
    raw = raw.strip() if isinstance(raw, str) and raw.strip() else "unknown"
    return f"This is the benchmark being evaluated: {raw}."


@functools.lru_cache(maxsize=30000)
def _embed_with(text: str, ename: str) -> Tensor:
    # L2-normalized last-token pool under a specific embedder; cached per (text, embedder).
    tok, qw = _S["embedders"][ename]
    enc = tok(
        [text], padding=True, truncation=True, max_length=QWEN_MAX_LEN, return_tensors="pt"
    ).to(_S["device"])
    with torch.no_grad():
        h = qw(**enc).last_hidden_state
        pooled = _last_token_pool(h, enc["attention_mask"])
        pooled = F.normalize(pooled, p=2, dim=1)
    return pooled.float().squeeze(0)


def _raw_logit(input: dict) -> float | None:
    """Pre-temperature head logit, averaged over members. None for malformed input.

    The bench name enters only when a member has use_bench_offset=True; cal also
    reads ``benchmark``.
    """
    subj_text = input.get("subject_content", "")
    item_text = input.get("item_content", "")
    if not isinstance(subj_text, str) or not isinstance(item_text, str):
        return None
    device = _S["device"]
    members = _S["members"]
    cond_text = _condition_text(input.get("condition"))
    bench_text = _bench_text(input.get("benchmark"))
    with torch.no_grad():
        logits = []
        for m, ename in members:
            item_qwen = _embed_with(item_text, ename).unsqueeze(0).to(device)
            subj_qwen = _embed_with(subj_text, ename).unsqueeze(0).to(device)
            h_s = m.encode_subject(subj_qwen)
            h_i = m.encode_cold_item(item_qwen)
            co = (
                m.condition_offset(_embed_with(cond_text, ename).unsqueeze(0).to(device)).squeeze(-1)
                if getattr(m, "use_condition", False) else None
            )
            bo = (
                m.bench_offset(_embed_with(bench_text, ename).unsqueeze(0).to(device)).squeeze(-1)
                if getattr(m, "use_bench_offset", False) else None
            )
            logits.append(float(m.score(h_s, h_i, co, bo).squeeze().item()))
    if len(logits) == 1:
        return logits[0]
    # Ensemble: average member probs at deploy T, return the effective raw logit so
    # the downstream T+cal path reproduces the mean prob.
    T = _COLD_SUBJECT_TEMP
    p = sum(1.0 / (1.0 + math.exp(-l / T)) for l in logits) / len(logits)
    p = min(1.0 - 1e-6, max(1e-6, p))
    return T * math.log(p / (1.0 - p))


_T_GRID = [0.7, 0.9, 1.1, 1.3, 1.5, 1.8, 2.2, 2.7, 3.3, 4.0, 5.0]
_T_N0 = float(os.environ.get("T_N0", "4.0"))  # per-bench T_b -> round-global T shrinkage
# Round-global T -> fixed deploy T shrinkage; -> inf recovers the fixed-T deploy exactly.
_T_GLOBAL_N0 = float(os.environ.get("T_GLOBAL_N0", "12.0"))


def _grid_T_mle(pairs: list[tuple[float, int]]) -> float:
    # Temperature in _T_GRID minimizing label NLL on (raw_logit, label) pairs.
    n = len(pairs)

    def _nll_at(T: float) -> float:
        s = 0.0
        for rl, y in pairs:
            p = 1.0 / (1.0 + math.exp(-rl / T))
            s -= math.log(max(1e-6, p if y == 1 else 1.0 - p))
        return s / n

    return min(_T_GRID, key=_nll_at)


def _fit_global_T(pairs: list[tuple[float, int]]) -> float:
    # Round-global T from all pooled labels, shrunk toward _COLD_SUBJECT_TEMP in
    # 1/T space by n/(n+_T_GLOBAL_N0). Anchors no-label benches + the per-bench shrink.
    if not pairs:
        return _COLD_SUBJECT_TEMP
    n = len(pairs)
    T_mle = _grid_T_mle(pairs)
    w = n / (n + _T_GLOBAL_N0)
    inv_T = w * (1.0 / T_mle) + (1.0 - w) * (1.0 / _COLD_SUBJECT_TEMP)
    return 1.0 / inv_T


def _fit_category(pairs: list[tuple[float, int]], T0: float | None = None) -> dict:
    """Per-category ``cal``: (1) per-bench T_b (grid MLE, shrunk toward T0 in 1/T
    space), then (2) a reliability-weighted blend toward the bench base rate at T_b."""
    if T0 is None:
        T0 = _COLD_SUBJECT_TEMP
    n = len(pairs)
    base = sum(y for _, y in pairs) / n

    T_mle = _grid_T_mle(pairs)
    w_T = n / (n + _T_N0)
    # Shrink in 1/T (sharpness) space, the natural Platt-slope prior.
    inv_T_b = w_T * (1.0 / T_mle) + (1.0 - w_T) * (1.0 / T0)
    T_b = 1.0 / inv_T_b

    def _p_b(rl: float) -> float:
        return 1.0 / (1.0 + math.exp(-rl / T_b))

    model_nll = -sum(
        math.log(max(_p_b(rl) if y == 1 else 1.0 - _p_b(rl), 1e-6)) for rl, y in pairs
    ) / n
    bclip = min(1.0 - 1e-6, max(1e-6, base))
    base_nll = -sum(math.log(bclip if y == 1 else 1.0 - bclip) for _, y in pairs) / n
    raw_w = max(0.0, min(1.0, (model_nll - base_nll) / 0.15))
    alpha = raw_w * (n / (n + _CAL_N0))
    return {"T": T_b, "base": base, "alpha": alpha, "n": n}


def _round_corrections(labeled: list[dict]) -> tuple[float, dict[str, dict]]:
    # Per-category corrections + round-global T, fit once and cached by id(labeled).
    # No-label categories get no blend but DO inherit the round-global T (see predict).
    key = id(labeled)
    cached = _CORRECTION_CACHE.get(key)
    if cached is not None:
        return cached
    groups: dict[str, list[tuple[float, int]]] = {}
    all_pairs: list[tuple[float, int]] = []
    for ex in labeled:
        if not isinstance(ex, dict):
            continue
        bench = ex.get("benchmark")
        label = ex.get("label")
        if not isinstance(bench, str) or label not in (0, 1):
            continue
        rl = _raw_logit(ex)
        if rl is None or not math.isfinite(rl):
            continue
        groups.setdefault(_canon(bench), []).append((rl, int(label)))
        all_pairs.append((rl, int(label)))
    global_T = _fit_global_T(all_pairs)
    corr = {bk: _fit_category(p, global_T) for bk, p in groups.items() if p}
    result = (global_T, corr)
    _CORRECTION_CACHE[key] = result
    return result


def predict(input: dict, labeled: list[dict] | None = None) -> float:
    """Probability the subject passes this (cold) item.

    ``labeled`` (<=25/round, same list reused) fits per-category ``cal`` corrections,
    cached by id(labeled). Wrapped in try/except so a bug returns CRASH_FALLBACK
    rather than blowing up the round.
    """
    try:
        raw = _raw_logit(input)
        if raw is None:
            return DEFAULT_PROBABILITY
        # NaN/inf -> sigmoid NaN, which Codabench may silently read as 0.5; route to
        # CRASH_FALLBACK so the score channel reveals it.
        if not math.isfinite(raw):
            return CRASH_FALLBACK
        bench = input.get("benchmark")
        corr = None
        round_T = _COLD_SUBJECT_TEMP
        if _CORRECTION_MODE == "cal" and labeled:
            round_T, corrs = _round_corrections(labeled)
            if isinstance(bench, str):
                corr = corrs.get(_canon(bench))
        # T precedence: per-bench T_b > round-global T > fixed deploy T.
        T = corr["T"] if corr is not None else round_T
        p = float(torch.sigmoid(torch.tensor(raw / T)).item())
        if corr is not None:
            p = (1.0 - corr["alpha"]) * p + corr["alpha"] * corr["base"]
        if not math.isfinite(p):
            return CRASH_FALLBACK
        return p
    except Exception:
        return CRASH_FALLBACK
