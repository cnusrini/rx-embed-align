# Reproducible benchmarks

```sh
python benchmarks/eval_rxnorm_retrieval.py --output benchmarks/results_sample.json
```

The evaluator measures warm single-query encoding plus search, recall@1,
recall@5 and MRR over the seven synthetic queries in `data/sample/`. It records
platform, dependency versions, thread environment, repetitions, mean/p50/p95
latency, vocabulary size and build time. Results are smoke checks with no clinical
validity. Index rebuild/startup and fixture loading are excluded from query time.

See `benchmarks/results_sample.json` in the source repository for measured numbers.
No RapidFuzz, BM25 or PubMedBERT comparisons have yet been run. Full-vocabulary
accuracy, peak RAM, calibrated confidence, INT8 speedups and <2/<3 ms latency
claims require representative datasets and hardware-specific measurement.

To evaluate another encoder, reuse the same held-out queries and concept release,
record weight/tokenizer identity, separate encoding/retrieval/reranking latency,
and control CPU threads. Never train on the benchmark queries.
