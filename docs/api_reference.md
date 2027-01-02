# API reference

::: rx_embed_align.index

::: rx_embed_align.models

::: rx_embed_align.model

::: rx_embed_align.noise

::: rx_embed_align.miner

::: rx_embed_align.exceptions

## Interpreting alignment output

`AlignmentCandidate.raw_score` is cosine similarity used to rank retrieved
candidates. It is not a probability. `AlignmentCandidate.confidence` is an
optional externally calibrated probability and remains `null` when calibration
is unavailable; the current retrieval path does not calculate it.

An `AlignmentResult` is a candidate-retrieval response, not an accepted medication
match or a clinical decision. See
[Interpreting similarity scores and reviewing candidates](similarity_and_review.md)
and [Calibration and abstention](calibration_and_abstention.md) for interpretation,
review guidance, and the status of planned calibration work.
