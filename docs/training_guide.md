# Preparing training data

v0.1.0 prepares triplets; it does not train or download transformer models.

```python
from rx_embed_align.miner import load_rrf, mine_triplets

concepts = load_rrf("/path/to/pinned-rxnorm/rrf")
triplets = mine_triplets(concepts, seed=42)
```

The directory must contain RXNCONSO.RRF and RXNREL.RRF. Obtain them from
[NLM](https://www.nlm.nih.gov/research/umls/rxnorm/docs/rxnormfiles.html) and keep the
release version and applicable data terms. Unknown ontology attributes are not
inferred from names. Review ingredient/PIN semantics and component signatures
before using these triplets to train a model.

Normalized JSONL/Parquet accepts `rxcui`, `canonical_name`, `tty`, `ingredients`,
`strength` and `dose_form`. An rx-arrow bundle needs an explicit schema adapter;
no automatic compatibility with an unspecified bundle version is promised.

For future training, split held-out data by ingredient family before augmentation,
deduplicate equivalent targets, measure false negatives, record seeds and weight
licenses, and evaluate strength/form errors separately. InfoNCE, mixed precision,
checkpoints and Hub publication belong to the v0.2.0 roadmap.
