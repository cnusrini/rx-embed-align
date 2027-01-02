# Align a pharmacy list offline

From a checkout root, build a fresh sample index:

```sh
rx-embed-align build-index data/sample/sample_rxnorm_concepts.jsonl /tmp/rx-index
rx-embed-align align /tmp/rx-index 'acetaminophen 500 mg tab UD' --top-k 3
rx-embed-align batch /tmp/rx-index descriptions.txt --top-k 3
```

`descriptions.txt` contains one description per UTF-8 line. Blank lines are skipped;
results retain order and repeated descriptions. Output is JSONL with `query` and
`candidates`. `SYN-*` results refer only to fictitious fixtures. Build from a pinned,
validated real RxNorm vocabulary to retrieve actual identifiers.

Each candidate includes a `raw_score` (cosine similarity) and a `confidence`
field. The current retrieval path leaves `confidence` as `null`: the cosine score
has not been calibrated as a probability. A higher score ranks a candidate ahead
of another result; it does not establish a correct medication match or a safe
acceptance threshold.

Review ingredient, strength and units, dose form, route, and release characteristics.
For example, a query that says only `metoprolol 50 mg` may not distinguish immediate-
release from extended-release products. The aligner retrieves candidates; it does
not make medication decisions. See [Interpreting similarity scores and reviewing
candidates](../similarity_and_review.md) for an example response and review checklist,
and [Calibration and abstention](../calibration_and_abstention.md) for planned work.
