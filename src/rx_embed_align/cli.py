# SPDX-License-Identifier: Apache-2.0
"""Offline JSON CLI; no model downloads or network calls."""

import json
from pathlib import Path
from typing import Annotated, cast

import typer

from rx_embed_align.index import Backend, DrugAligner, DrugIndex
from rx_embed_align.miner import load_concepts, load_rrf, mine_triplets

app = typer.Typer(no_args_is_help=True)
InputFile = Annotated[Path, typer.Argument(exists=True, dir_okay=False)]
IndexDirectory = Annotated[Path, typer.Argument(exists=True, file_okay=False)]
TopK = Annotated[int, typer.Option(min=1)]


@app.command("build-index")
def build_index(
    concepts: InputFile, output: Path, backend: Annotated[str, typer.Option()] = "numpy"
) -> None:
    """Build an offline baseline index from JSONL/normalized Parquet concepts."""
    if backend not in {"numpy", "faiss", "hnsw"}:
        raise typer.BadParameter("backend must be numpy, faiss, or hnsw")
    index = DrugIndex.build(load_concepts(concepts), backend=cast(Backend, backend))
    index.save(output)
    typer.echo(json.dumps({"concepts": len(index.concepts), "backend": backend}))


@app.command()
def align(index: IndexDirectory, query: str, top_k: TopK = 5) -> None:
    """Emit one AlignmentResult as JSON."""
    result = DrugAligner(DrugIndex.load(index)).align(query, top_k=top_k)
    typer.echo(result.model_dump_json())


@app.command()
def batch(index: IndexDirectory, queries: InputFile, top_k: TopK = 5) -> None:
    """Read one description per nonblank line and emit JSONL."""
    aligner = DrugAligner(DrugIndex.load(index))
    with queries.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                typer.echo(aligner.align(line.strip(), top_k=top_k).model_dump_json())


@app.command("mine")
def mine(
    source: Annotated[Path, typer.Argument(exists=True)], seed: Annotated[int, typer.Option()] = 0
) -> None:
    """Emit hard-negative triplets from JSONL/Parquet or an RRF directory."""
    concepts = load_rrf(source) if source.is_dir() else load_concepts(source)
    for triplet in mine_triplets(concepts, seed=seed):
        typer.echo(triplet.model_dump_json())
