# Interpreting similarity scores and reviewing candidates

The aligner retrieves and ranks possible terminology matches. A ranked candidate is a retrieval result, not an accepted medication match and not a prescribing or dispensing decision.

## Example output

The following JSON is illustrative. The `SYN-*` identifiers and scores are synthetic examples, not RxNorm identifiers or measured benchmark results.

```json
{
  "query": "amoxicillin 250 mg",
  "candidates": [
    {
      "rxcui": "SYN-AMOX-250-CAP",
      "canonical_name": "amoxicillin 250 mg oral capsule",
      "tty": "SCD",
      "raw_score": 0.86,
      "confidence": null
    },
    {
      "rxcui": "SYN-AMOX-250-5ML-SUSP",
      "canonical_name": "amoxicillin 250 mg per 5 mL oral suspension",
      "tty": "SCD",
      "raw_score": 0.79,
      "confidence": null
    }
  ]
}
```

- `query` is the input text supplied to the aligner.
- `candidates` is the ordered list returned by retrieval, with the highest `raw_score` first.
- `rxcui` identifies the retrieved concept. Values prefixed with `SYN-` in examples and fixtures are synthetic; they are not real RxNorm identifiers.
- `canonical_name` is the terminology name stored for the candidate.
- `tty` is the concept's RxNorm term type when the source vocabulary provides it.
- `raw_score` is the cosine similarity between the normalized query vector and candidate vector. It is a ranking signal, not a probability. It is bounded to [-1, 1].
- `confidence` is reserved for an externally calibrated probability. It is `null` when no calibration has been supplied; the current retrieval implementation does not turn cosine similarity into a probability.

The numbers above only demonstrate the response shape. They must not be used as score thresholds or evidence of matching accuracy.

## How to interpret the score

A higher cosine score means that a candidate is closer to the query in the current encoder's vector space. It does not mean that the candidate has that percentage chance of being correct. For example, `raw_score: 0.86` does **not** mean an 86% probability of a correct match.

Use the score to inspect and order retrieved candidates for the same query and index. Do not treat it as a calibrated confidence value, a universal acceptance threshold, or a safety assessment. Scores can depend on the encoder, its preprocessing, the indexed vocabulary, and the query text. The default `HashingEncoder` is a deterministic, untrained lexical baseline, not a biomedical transformer.

## Why strength and dose form matter

Short or incomplete descriptions can retrieve candidates that look similar while differing in clinically important attributes. For example:

- `metoprolol 50 mg` may be insufficient to distinguish metoprolol tartrate immediate-release tablets from metoprolol succinate extended-release tablets.
- `amoxicillin 250 mg` may not tell you whether the source refers to a 250 mg capsule or a 250 mg per 5 mL oral suspension. The amount and its denominator matter.

These examples illustrate ambiguity; they are not recommendations about which product to use. Do not infer missing strength, salt, release characteristics, route, or dosage form from the top-ranked result.

## Human review before using a match

Treat every result as a candidate for review. A qualified reviewer should compare the source description with the candidate and the underlying terminology record, including:

1. Active ingredient and relevant salt or ingredient form.
2. Strength and units, including concentration denominators such as mg/mL or mg/5 mL.
3. Dose form and route of administration.
4. Release characteristics (for example, immediate-release versus extended-release).
5. Any additional product details required by the intended workflow, such as brand or package information.

When the source is incomplete, candidates conflict on a meaningful attribute, or the reviewer cannot establish equivalence, do not accept a match solely because it ranks first. Obtain the missing information or route the case for appropriate human review. The current aligner returns ranked candidates; it does not implement a clinical approval or abstention policy.

For the field definitions, see the [API reference](api_reference.md). Calibration and explicit abstention behavior are future work; see [Calibration and abstention](calibration_and_abstention.md). The [pharmacy-list tutorial](tutorials/01_align_pharmacy_list.md) shows the retrieval workflow.
