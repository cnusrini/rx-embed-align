# Local CPU deployment

v0.1.0 runs the offline hashing baseline with NumPy or an optional native backend.
Install `.[faiss]` or `.[hnsw]` before selecting a backend:

```sh
rx-embed-align build-index data/sample/sample_rxnorm_concepts.jsonl /tmp/rx-hnsw --backend hnsw
rx-embed-align align /tmp/rx-hnsw 'acetaminophen 500 mg tab'
```

Saved vectors are portable; ANN structures rebuild during load. Restrict artifact
sources and size in your deployment environment. Provision dependencies before
entering an offline environment.

INT8 ONNX export and inference are planned for v0.2.0. There is currently no
`export-onnx` command. The release must verify tokenizer parity, dynamic axes,
quantized/unquantized retrieval agreement, CPU compatibility, and latency before
publishing an ONNX deployment tutorial or a speedup claim.
