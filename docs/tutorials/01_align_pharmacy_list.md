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
validated real RxNorm vocabulary to retrieve actual identifiers. Review candidates;
cosine scores are not calibrated acceptance decisions.
