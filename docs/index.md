# rx-embed-align

Offline drug retrieval and ontology-guided mining, starting with a reproducible
lexical baseline. Install from a source checkout using Python 3.10–3.12:

```sh
python -m pip install -e .
```

```python
from rx_embed_align import DrugAligner, DrugIndex
from rx_embed_align.miner import load_concepts

concepts = load_concepts("data/sample/sample_rxnorm_concepts.jsonl")
aligner = DrugAligner(DrugIndex.build(concepts))
print(aligner.align("acetaminophen 500 mg tab UD", top_k=1).model_dump_json())
```

Run from the checkout root. Sample identifiers are synthetic. The default encoder
is untrained, similarity is not a probability, and confidence is null. Retrieved
candidates require review; they are not automatic medication decisions. Read
[how to interpret scores and review candidates](similarity_and_review.md) before
using results in a workflow.

See the [architecture](architecture.md), [benchmarks](benchmarks.md),
[API reference](api_reference.md), and the planned
[calibration and abstention notes](calibration_and_abstention.md).
