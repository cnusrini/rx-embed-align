# SPDX-License-Identifier: Apache-2.0
"""Reproducible synthetic retrieval smoke benchmark, not a clinical evaluation."""

import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path
from typing import cast

import numpy as np

from rx_embed_align import DrugIndex
from rx_embed_align.index import Backend
from rx_embed_align.miner import load_concepts

ROOT = Path(__file__).resolve().parents[1]


def evaluate(*, repeats: int = 100, backend: Backend = "numpy") -> dict[str, object]:
    """Measure warm encoding+search latency and retrieval metrics on synthetic pairs."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    source = ROOT / "data/sample"
    concepts = load_concepts(source / "sample_rxnorm_concepts.jsonl")
    queries = [
        json.loads(line) for line in (source / "synthetic_noisy_rx.jsonl").read_text().splitlines()
    ]
    start = time.perf_counter_ns()
    index = DrugIndex.build(concepts, backend=backend)
    build_ms = (time.perf_counter_ns() - start) / 1e6
    ranks = []
    for item in queries:
        identifiers = [c.rxcui for c in index.search(item["query"], top_k=len(concepts))]
        ranks.append(identifiers.index(item["expected_rxcui"]) + 1)
    # Explicit warmup before timing; includes each query's encoder call in timing.
    for item in queries:
        index.search(item["query"])
    latencies = []
    for _ in range(repeats):
        for item in queries:
            start = time.perf_counter_ns()
            index.search(item["query"])
            latencies.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "scope": "synthetic smoke benchmark; not a clinical accuracy estimate",
        "encoder": index.encoder.fingerprint,
        "backend": backend,
        "concept_count": len(concepts),
        "query_count": len(queries),
        "repeats": repeats,
        "timed_queries": len(latencies),
        "top_k_timed": min(5, len(concepts)),
        "recall_at_1": sum(r == 1 for r in ranks) / len(ranks),
        "recall_at_5": sum(r <= 5 for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks) / len(ranks),
        "build_ms": build_ms,
        "latency_ms": {
            "mean": float(np.mean(latencies)),
            "p50": float(np.percentile(latencies, 50)),
            "p95": float(np.percentile(latencies, 95)),
        },
        "timing_includes": "query encoding, normalization, search, result validation",
        "timing_excludes": "fixture load, index build/load, process startup, warmup",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "dependencies": {name: importlib.metadata.version(name) for name in ["numpy", "pydantic"]},
        "thread_environment": {
            key: os.environ.get(key)
            for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
        },
    }


def main() -> None:
    """Write measured metrics; never substitute static target numbers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/results_sample.json")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--backend", choices=["numpy", "faiss", "hnsw"], default="numpy")
    args = parser.parse_args()
    result = evaluate(repeats=args.repeats, backend=cast(Backend, args.backend))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
