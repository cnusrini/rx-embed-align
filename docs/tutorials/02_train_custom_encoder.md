# Integrate a custom encoder

Training is planned for v0.2.0. Today you can provide an already available local
encoder satisfying `rx_embed_align.model.Encoder`:

```python
from collections.abc import Sequence
import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer


class LocalEncoder:
    def __init__(self, directory: str, fingerprint: str) -> None:
        self.model = SentenceTransformer(directory, local_files_only=True)
        self.fingerprint = fingerprint

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return np.asarray(self.model.encode(list(texts)), dtype=np.float32)
```

Install the `transformers` extra and provision weights separately. Use a fingerprint
that identifies the exact weight revision, tokenizer and preprocessing configuration.
Pass the same encoder to `DrugIndex.build(concepts, encoder)` and
`DrugIndex.load(directory, encoder)`. Outputs must be finite nonzero two-dimensional
matrices with one row per input. This integration example does not train weights.
