# rx-embed-align

Offline drug entity retrieval and ontology-guided hard-negative mining for Python 3.10–3.12.

[![CI](https://github.com/cnusrini/rx-embed-align/actions/workflows/ci.yml/badge.svg)](https://github.com/cnusrini/rx-embed-align/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

The v0.1.0 foundation includes deterministic pharmacy noise, explicit-attribute
hard-negative mining, RxNorm RRF ingestion, normalized Parquet/JSONL interchange,
NumPy cosine retrieval, optional FAISS/HNSW indexes, portable persistence, and a JSON CLI.
The default encoder is a small **untrained lexical hashing baseline**. No transformer
weights are bundled or downloaded. Confidence is `null` until calibration is implemented.

## Community

Join our [Discord community](https://discord.gg/DfKbAwmNG) to ask questions,
share ideas, and collaborate on rx-embed-align.

## Install from source

```sh
python -m pip install -e '.[dev,docs]'
# Optional backends/importer:
python -m pip install -e '.[faiss,hnsw,parquet]'
```

PyPI publication is planned for v0.2.0; the command above installs this checkout.

## Offline quickstart

Run from the repository root:

```python
from rx_embed_align import DrugAligner, DrugIndex
from rx_embed_align.miner import load_concepts

concepts = load_concepts("data/sample/sample_rxnorm_concepts.jsonl")
aligner = DrugAligner(DrugIndex.build(concepts))
print(aligner.align("acetaminophen 500 mg tab UD", top_k=1).model_dump_json())
```

The sample returns `SYN-001`, a deliberately fictitious identifier, with a cosine
score and unset confidence. These fixtures contain no PHI and are not verified
RxNorm records. For actual RxCUIs, build an index from a pinned NLM RxNorm release.

```sh
rx-embed-align build-index data/sample/sample_rxnorm_concepts.jsonl /tmp/rx-demo-index
rx-embed-align align /tmp/rx-demo-index 'acetaminophen 500 mg tab UD' --top-k 3
rx-embed-align mine data/sample/sample_rxnorm_concepts.jsonl --seed 0
python benchmarks/eval_rxnorm_retrieval.py --output benchmarks/results_sample.json
```

Index output directories must be new. `batch` reads UTF-8 descriptions one per line
and emits one JSON object per nonblank input line. `build-index --backend faiss`
and `--backend hnsw` require the corresponding optional dependency.

## Status and validation

Accuracy and latency on seven synthetic examples are smoke measurements, not a
clinical evaluation. See [benchmark methodology](docs/benchmarks.md) and the measured
[JSON artifact](benchmarks/results_sample.json). `<2 ms` retrieval and `<3 ms`
end-to-end latency remain unverified release targets for representative RxNorm data.

Training, INT8 ONNX, pretrained weights, probability calibration, and reranking are
roadmap work. See [REQUIREMENTS.md](REQUIREMENTS.md) for scope and acceptance criteria.

```sh
pytest
ruff check .
ruff format --check .
mypy --strict src/rx_embed_align
python -m build
mkdocs build --strict
```

[Documentation source](docs/index.md) · [Contributing](CONTRIBUTING.md) ·
[Code of conduct](CODE_OF_CONDUCT.md). GitHub Pages deployment is configured;
a hosted site requires pushing this repository and enabling Pages via GitHub Actions.
