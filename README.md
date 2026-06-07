# predictive-evaluation

Predicts whether an LLM (the "subject") passes a benchmark item, from the item's
content and the subject's identity, a **cold** setting, with no response trace.
It's a content-based IRT model over Qwen embeddings:

```
h_s = subject_tower(subject_qwen);  h_i = item_tower(item_qwen)
logit = lowrank(h_s, h_i) + (ability(h_s) - difficulty(h_i)) + bias
        [+ condition_offset(cond_qwen)] [+ bench_offset(bench_qwen)]
```

Pure PyTorch, no graph, no message passing. Data is a flat in-memory table of
interactions (`interactions.py`).

## Toolchain

- Python >= 3.12 with [`uv`](https://github.com/astral-sh/uv); scripts use PEP 723
  shebangs and run via `uv run`.
- `torch_measure`: private dep (`github.com/aims-foundations/torch_measure`)
  providing `list_datasets()` / `load(name)` over 16 benchmarks.

## Pipeline

Outputs nest under `state/` (gitignored). Each preprocess step is idempotent
(`--force` to redo).

1. `preprocess.py items [--benchmarks ...]`: Qwen-embed item prompts.
2. `preprocess.py subjects`: Qwen-embed subject identity text (subject tower).
3. `preprocess.py conditions`: Qwen-embed distinct `test_condition` strings.
4. `preprocess.py benchmarks`: Qwen-embed benchmark names.
5. `train.py [--benchmarks ...]`: build the flat dataset on the fly and train into
   `state/models/{my_model.pt, model.json, lookups.json}`.

Driver: `run.sh [benchmark...]` (no args = all benches). It pins the 8B embedder
and the deploy flags.

## Deploy config (locked-in: `variant_noens_T2p95`)

- Embedder Qwen3-Embedding-8B; `--use_condition --use_bench_offset`; a single
  model (no ensemble); temperature `_COLD_SUBJECT_TEMP` in `model.py`.
- `condition` and `bench` names enter **only** as zero-init residual logit offsets
  (not categorical, not in the towers). Both transfer to cold benches via the Qwen
  semantic similarity of the framed text.

## Submission

`bundle.py` zips the platform surface (`model.py`, `labeling.py`, `my_model.py`,
`state/models/{model.json, my_model.pt, lookups.json}`, `requirements.txt`,
`models.txt`) into `submissions/<timestamp>.zip`, AST-stripping comments and
docstrings from the `.py` files. `pull_bundle.sh` builds and pulls the latest.

