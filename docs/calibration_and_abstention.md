# Calibration and abstention

**Status: planned.** The current v0.1.x retrieval implementation does not provide a calibrated match probability or an automatic abstention decision.

## Current behavior

The aligner returns candidates ranked by cosine similarity. `raw_score` is a similarity value, not a probability. The `confidence` field is `null` unless a separately calibrated value is explicitly provided; the current search path does not calculate one.

A caller must not convert a raw cosine score into a probability by relabeling it, multiplying it by 100, or applying an arbitrary threshold. The current API also does not decide that a result is safe to accept or that a query should be rejected.

## Future calibration work

Any future calibration component should be evaluated on a representative, labeled validation set that is separate from training data. Its documentation should identify at least:

- The vocabulary snapshot and provenance.
- The encoder, tokenizer, preprocessing, and model/weight revision.
- The definition of a positive match and the labeling/review process.
- The validation split, calibration method, metrics, and evaluation date.
- The populations and workflows for which the probability estimate has been validated.

Calibration should be versioned with the encoder and data context. A probability estimate validated for one vocabulary, encoder, or population should not be assumed to transfer to another without evaluation.

## Future abstention work

An abstention policy may decline to make an automatic suggestion when evidence is insufficient, required attributes are missing, candidates disagree on strength or dose form, or calibrated uncertainty is too high. Its operating point must be selected and evaluated for the intended workflow, taking the consequences of false matches and unnecessary review into account.

Until such a policy is implemented and validated, applications should treat retrieved candidates as review material and require the appropriate human decision process. See [Interpreting similarity scores and reviewing candidates](similarity_and_review.md) and the [API reference](api_reference.md).
