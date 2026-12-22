# `rx-embed-align` — Detailed Software Requirements & Architecture Specification

**Package:** `rx-embed-align`

**Repository:** `cnusrini/rx-embed-align`

**Initial version:** `v0.1.0`

**Domain:** Biomedical NLP / Contrastive Representation Learning / Pharmacy Informatics

**Target runtime:** Python 3.10–3.12; PyTorch; Sentence-Transformers / Hugging Face;
FAISS / HNSWlib; ONNX Runtime; Pydantic v2; Typer

**License:** Apache-2.0

**Intended repository visibility:** Public

> Source completeness: the supplied specification ends mid-FR-04 and resumes at
> the release roadmap. Sections below consolidate the supplied requirements and
> explicitly identify engineering decisions. They do not imply that omitted source
> requirements were supplied or that roadmap functionality already exists.

## 1. Project Overview & Problem Motivation

### 1.1 Executive Summary

Build a lightweight offline drug entity resolution library that maps noisy pharmacy
text to canonical RxNorm Concept Unique Identifiers (RxCUIs). The target architecture
combines ontology-guided sibling hard negatives, a contrastive bi-encoder, an optional
cross-encoder reranker, FAISS/HNSW retrieval, and INT8 ONNX CPU inference.

Target end-to-end latency is **<3 ms** on a documented laptop CPU, with **<2 ms**
retrieval. These are performance objectives, not established measurements. Encoding,
retrieval, reranking, batch size, thread count and warm/cold startup must be reported
separately before a performance claim is published.

### 1.2 Statement of Need

Pharmacy descriptions include abbreviations, misspellings, reordered tokens,
brand/generic names, strength units and package metadata. Representative strings:

- `Triamcinolone Acetonide 0.1% Top Crm 80gm`
- `Acetaminophen 500mg Tab UD`
- `Metformin HCl ER 1000 MG Oral Tab`

Lexical retrieval may confuse units or aliases. Generic biomedical embeddings may
rank same-ingredient drugs above the correct strength or form. Hosted services add
network dependence. The design must support fully local operation after artifacts
and dependencies are obtained. Offline operation alone does not establish regulatory
compliance, clinical suitability, or comparative superiority over an external API.
API limits and comparative accuracy require separately dated evidence.

## 2. Engineering & Open-Source Quality Standards

- Apache-2.0 root LICENSE and SPDX header on every Python source, test and benchmark.
- Ubuntu Python 3.10/3.11/3.12 CI, plus macOS and Windows checks.
- `pytest --cov=rx_embed_align` enforces **>=95%**, with branch coverage enabled.
- All public APIs annotated; `mypy --strict src/rx_embed_align`, `ruff check .`,
  and `ruff format --check .` pass.
- MkDocs Material documentation with mkdocstrings API reference; GitHub Actions
  configures Pages deployment at `https://cnusrini.github.io/rx-embed-align/`.
- Synthetic, public-safe offline fixtures; tests and quickstart require no PHI,
  model download, internet connection, or GPU after installation.
- Offline default tests target <5 seconds, excluding dependency installation and
  first import warmup. Optional native backends are tested separately.
- Wheel and source archives omit `.git`, `.venv`, `.DS_Store`, `._*`, caches,
  checkpoints and local output artifacts.
- Benchmark artifacts describe provenance, machine, dependency versions and scope.
  Do not substitute synthetic performance for a held-out RxNorm evaluation.

## 3. Repository Directory Structure

```text
rx-embed-align/
├── .github/ISSUE_TEMPLATE/       # Bug, feature and good first issue templates
├── .github/workflows/           # CI and Pages deployment
├── benchmarks/                  # Retrieval evaluator and measured sample artifact
├── data/sample/                 # Synthetic concepts and noisy query JSONL
├── docs/                        # Architecture, tutorials, benchmarks and API
├── src/rx_embed_align/
│   ├── __init__.py              # Public exports and version
│   ├── cli.py                   # build-index, align, batch, mine
│   ├── exceptions.py            # Domain and index errors
│   ├── index.py                 # NumPy/FAISS/HNSW retrieval and persistence
│   ├── miner.py                 # Explicit attributes, JSONL/Parquet and RRF
│   ├── model.py                 # Encoder protocol and offline baseline
│   ├── models.py                # Pydantic v2 interchange models
│   ├── noise.py                 # Seeded synthetic perturbations
│   └── py.typed
├── tests/                       # Offline functional and corruption tests
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE
├── mkdocs.yml
├── pyproject.toml
├── README.md
└── REQUIREMENTS.md
```

Planned additions: `export.py`, `test_export.py`, transformer training tests,
`benchmarks/baselines.py`, and `paper/{main.tex,refs.bib,figures/}`. Do not create
empty implementations or fabricated manuscript/benchmark results merely to match
an aspirational directory tree.

## 4. Detailed Functional Requirements

### 4.1 Synthetic Pharmacy Noise & Ontology Hard-Negative Mining

**FR-01 — Pharmacy noise (`noise.py`).**

Support Tablet→Tab, Capsule→Cap, Ointment→Oint, Cream→Crm, Solution→Soln,
Suspension→Susp and Topical→Top. Convert mass units exactly with decimal arithmetic
(500 mg↔0.5 g, 1000 mcg→1 mg). A 0.1%↔1 mg/g transformation requires explicit
w/w context; unspecified or w/v percentages must never be treated as w/w.
Support opt-in package/route suffixes (80gm, UD, PO, OPHTH, EXT), seeded token
permutations that preserve numeric-unit groups, and deterministic keyboard typos
that leave numeric values unchanged. Generated perturbations are synthetic training
examples; adding a suffix does not validate a route or package size.

**FR-02 — Ontology-guided negatives (`miner.py`).**

Construct `(anchor_noisy, positive_rxcui, hard_negative_rxcui)` triplets from
canonical attributes or supported NLM RRF relationships. Negatives must have the
same nonempty complete IN/PIN set and a known different strength or dose form;
sharing only one ingredient in a combination is insufficient. Do not treat missing
attributes or synonyms as evidence of a clinically different drug. Reject duplicate
identifiers. Filter suppressed, non-English and non-RXNORM RRF atoms/relationships.

RRF ingestion traverses RXCUI2→RXCUI1 using supported `has_ingredient`,
`has_precise_ingredient`, `consists_of`, `has_dose_form` and `tradename_of` edges.
SCDC ID sets represent component/strength signatures; DF IDs represent form
signatures. Packs can be indexed but are excluded from sibling mining until
quantity semantics are represented. RRF extraction is conservative and is not a
complete interpretation of every RxNorm relationship.

Parquet supports an explicit normalized Concept schema, with `ingredients` as a
list. Direct compatibility with an rx-arrow bundle requires a versioned schema
contract and integration fixtures; no unspecified bundle compatibility is claimed.

### 4.2 Contrastive Bi-Encoder & Two-Stage Reranking

**FR-03 — Contrastive training (`model.py`, v0.2.0).**

Train compact Hugging Face encoders, including MiniLM and selected biomedical
backbones, with Multiple Negatives Ranking/InfoNCE and ontology negatives. Support
seeds, fp16/bf16 where available, checkpoints and reproducible configuration.
Prevent false negatives across equivalent targets and ingredient leakage across
train/evaluation splits. v0.1.0 supplies an Encoder protocol and an explicitly
untrained deterministic lexical hashing baseline. The baseline is not a substitute
for a trained biomedical encoder or evidence for biomedical retrieval accuracy.

**FR-04 — Vector retrieval (`index.py`).**

Build and load L2-normalized dense indexes using FAISS or HNSW; maintain a NumPy
exact-search backend for lightweight offline tests. Return top-K candidates with
`rxcui`, `canonical_name`, `tty`, `raw_score` and nullable `confidence`. Clamp numerical
roundoff to valid cosine bounds. Reject empty data, duplicate IDs, blank queries,
invalid K, zero/NaN/infinite vectors and dimension mismatch. Persist model identity,
format version, concepts, and non-pickle vectors. Require the matching encoder
fingerprint when loading custom embeddings. Preserve query order in batch output.
Target <2 ms retrieval must be verified on a representative, versioned vocabulary.

The supplied source cuts off here. The following requirements are implementation
clarifications and release acceptance decisions, rather than recovered source text.

### 4.3 Confidence, Reranking & ONNX (v0.2–v0.3)

`raw_score` is cosine similarity. Until a held-out calibrator exists, `confidence`
is null. Future probability estimates require calibration data, reliability plots,
calibration error, a saved calibrator version and an abstention policy. Cross-encoder
reranking must be optional and its latency measured separately. ONNX exports must
check CPU interoperability and retrieval agreement before INT8 performance claims.

### 4.4 CLI & Artifact Contracts

v0.1.0 commands: `build-index`, `align`, `batch`, `mine`. Outputs use JSON/JSONL.
Future `train`, `export-onnx`, and `bench` commands require implemented workflows.
Saved indexes use versioned JSON and NumPy data and never execute pickled objects.
Optional backends rebuild native structures from portable vectors on load; startup
cost is not included in warm query latency. Existing output directories are not
overwritten. Index artifacts must come from trusted provenance and be size-bounded
by the deploying application.

## 5. Nonfunctional Requirements & Architecture

Pipeline: canonical concepts → encoder → normalized vector store; noisy query →
same encoder → top-K search → optional future reranker/calibrator → structured result.
Mining is a separate offline data preparation stage. Public models use Pydantic v2;
encoders are injectable; native retrieval dependencies are optional imports.

No startup or query network calls are permitted. Future model download steps must
be explicit, and deployment guides must explain caching, pinned weights and licenses.
RxNorm release provenance and source vocabulary rights must accompany real data.
Raw pharmacy text must not be logged by default. Synthetic fixtures use deliberately
fictitious `SYN-*` identifiers and must never be described as verified RxCUIs.

## 6. Verification & Release Acceptance

| Area | Required evidence |
| --- | --- |
| Noise | Exact decimal conversions, w/w gate, reproducible RNG, numeric preservation |
| Mining | Same complete ingredient set, known strength/form difference, distinct IDs |
| RRF | Directional parsing, filtering, cyclic graph termination, malformed-row errors |
| Index | Canonical self-retrieval, save/load parity, encoder mismatch and corruption rejection |
| CLI | Build, align, ordered batch, mine and argument validation |
| Quality | >=95% coverage, strict typing, Ruff, clean build and strict MkDocs |
| Performance | Seeded benchmark, machine metadata, sample count, p50/p95 latency, recall/MRR |

CI installs dependencies before tests; tests run offline. GitHub publication, Pages
activation, PyPI upload, release tags, Hub artifacts and Zenodo deposits are external
release actions, not consequences of creating local files.

## 7. Roadmap

1. **v0.1.0 — Foundation:** repository layout, specification, Apache-2.0 and SPDX,
   synthetic fixtures, noise, miner, index, >=95% test coverage gate and MkDocs site.
2. **v0.2.0 — Training, ONNX & PyPI:** contrastive pretrained weights on Hugging Face
   Hub, INT8 ONNX CPU inference, PyPI publication, and reproducible lexical/BM25/
   PubMedBERT retrieval-versus-latency comparisons.
3. **v0.3.0 — Reranking & Community:** calibrated cross-encoder reranking, external
   contributions through good first issues, and an interactive Hugging Face Space.
4. **v1.0.0 — Archival Release & Manuscript:** <=4-page LaTeX software paper plus
   references, measured retrieval/latency figure, Zenodo DOI, reproducible artifacts.

## 8. References

- [NLM RxNorm technical documentation](https://www.nlm.nih.gov/research/umls/rxnorm/docs/techdoc.html)
- [NLM release files and terms](https://www.nlm.nih.gov/research/umls/rxnorm/docs/rxnormfiles.html)
- [Repository](https://github.com/cnusrini/rx-embed-align)
