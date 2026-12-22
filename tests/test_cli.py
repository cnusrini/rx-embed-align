# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

from conftest import ROOT
from test_miner import rrf_fixture
from typer.testing import CliRunner

from rx_embed_align.cli import app

runner = CliRunner()


def test_cli(tmp_path: Path) -> None:
    source = ROOT / "data/sample/sample_rxnorm_concepts.jsonl"
    index = tmp_path / "index"
    result = runner.invoke(app, ["build-index", str(source), str(index)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["concepts"] == 7
    result = runner.invoke(app, ["align", str(index), "acetaminophen 500 mg tab", "--top-k", "1"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["candidates"][0]["rxcui"] == "SYN-001"
    queries = tmp_path / "queries.txt"
    queries.write_text("acetaminophen 500 mg tab\n\nacetaminophen 325 mg tab\n")
    result = runner.invoke(app, ["batch", str(index), str(queries), "--top-k", "1"])
    assert result.exit_code == 0, result.output
    assert len(result.output.splitlines()) == 2
    result = runner.invoke(app, ["mine", str(source), "--seed", "3"])
    assert result.exit_code == 0, result.output
    assert len(result.output.splitlines()) == 10
    rrf_fixture(tmp_path)
    result = runner.invoke(app, ["mine", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert len(result.output.splitlines()) == 2
    assert (
        runner.invoke(app, ["build-index", str(source), str(index), "--backend", "bad"]).exit_code
        != 0
    )
    assert runner.invoke(app, ["align", str(index), "drug", "--top-k", "0"]).exit_code != 0
    assert runner.invoke(app, ["--help"]).exit_code == 0
