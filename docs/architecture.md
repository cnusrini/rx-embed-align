# Architecture

`Concept` → `Encoder.encode()` → L2 normalization → `DrugIndex` → ranked candidates.
Queries use the same encoder. NumPy uses exact cosine search; FAISS uses HNSW with
inner product; HNSWlib uses cosine distance. Returned scores are recomputed cosines.

Indexes save JSON metadata and float32 NumPy vectors with pickle disabled. Load
checks format version and encoder fingerprint and rebuilds the selected backend.
Custom encoder fingerprints must identify weights, tokenizer and preprocessing,
not merely dimension. Rebuilding ANN structures contributes startup time.

`PharmacyNoise` uses a local seeded RNG and Decimal unit conversion. Percent to
mg/g conversion requires explicit `w/w`; concentration denominators are otherwise
left unchanged. Suffix insertion is a synthetic perturbation, not clinical validation.

`mine_triplets` groups complete ingredient sets and requires a known strength/form
difference. The RRF loader follows RXCUI2→RXCUI1, uses SCDC sets as component
signatures and DF sets as form signatures, and filters suppressed/source atoms.
Only supported relationship paths are traversed. Pack quantities are not modeled.

Transformer InfoNCE training, cross-encoder reranking and probability calibration
are planned. `confidence=None` distinguishes an uncalibrated score from a probability.
