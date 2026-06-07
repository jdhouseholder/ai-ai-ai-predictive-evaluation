"""Acquisition for the adaptive-labeling channel: per-candidate score, platform
picks top-K per category (handbook section 2.2).

``ACQ_MODE`` selects the strategy. The platform sandbox ignores env vars, so the
default constant below is what ships. Modes: "uncertainty" (1-2|p-0.5|),
"coverage" (global prob-bucket fill), "per_bench_coverage" (bucket fill stratified
per bench, feeds the per-bench cal/T fits), "random".
"""

from __future__ import annotations

import os
import random as _random

from model import DEFAULT_PROBABILITY, predict

ACQ_MODE = os.environ.get("ACQ_MODE", "per_bench_coverage")

_N_BUCKETS = 5
_bucket_count: list[int] = [0] * _N_BUCKETS
_pb_bucket_count: dict[str, list[int]] = {}


def _reset() -> None:
    # Clear coverage state (offline harness only; the platform uses a fresh module per round).
    global _bucket_count, _pb_bucket_count
    _bucket_count = [0] * _N_BUCKETS
    _pb_bucket_count = {}


def acquisition_function(input: dict) -> float:
    if ACQ_MODE == "random":
        return _random.random()
    p = predict(input)
    if p is None:
        p = DEFAULT_PROBABILITY
    if ACQ_MODE == "uncertainty":
        return float(1.0 - 2.0 * abs(p - 0.5))
    if ACQ_MODE == "per_bench_coverage":
        bench = input.get("benchmark") or "_default_"
        if not isinstance(bench, str):
            bench = str(bench)
        counts = _pb_bucket_count.setdefault(bench, [0] * _N_BUCKETS)
        bucket = min(int(p * _N_BUCKETS), _N_BUCKETS - 1)
        rank = counts[bucket]
        counts[bucket] += 1
        return float(-rank)
    # "coverage" (global): -count_in_bucket, so top-K-per-category picks one per bucket.
    bucket = min(int(p * _N_BUCKETS), _N_BUCKETS - 1)
    rank = _bucket_count[bucket]
    _bucket_count[bucket] += 1
    return float(-rank)
