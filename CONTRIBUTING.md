# Contributing

Use Python 3.10–3.12. Create a virtual environment and run:

```sh
python -m pip install -e '.[dev,docs,faiss,hnsw,parquet]'
pytest
ruff check .
ruff format --check .
mypy --strict src/rx_embed_align
python -m build
mkdocs build --strict
```

The default NumPy tests require no native optional backends; missing optional
packages skip their integration checks. CI's integration job installs all three
extras. Keep tests synthetic and offline, add Apache-2.0 SPDX headers to every
Python file, and annotate public APIs. Do not upload patient data, licensed
vocabulary dumps, weights without provenance, or fabricated benchmark numbers.

Describe the problem, resulting behavior and validation in pull requests. Prefer
focused fixes. For a first contribution, improve a tutorial or add a test for an
explicit ontology edge case. Discuss model/training interface changes in an issue.

## Branch workflow

`feature` holds in-progress work, `dev` holds integrated work, and `main` holds
validated release-ready work. Make changes and commits on `feature`, run the
required checks, and push `feature`. Merge into `dev` and push remote `dev`
before merging remote `dev` into `main` and pushing remote `main`. Preserve
history with merge commits; do not force-push shared branches. Return to
`feature` for the next change.
