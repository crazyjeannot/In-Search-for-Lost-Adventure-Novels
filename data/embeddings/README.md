# Mean document embeddings

- `mean_embeddings.npy` — float32, shape (15162, 1024), L2-normalised.
- `mean_embeddings_ids.txt` — one novel identifier per line, row-aligned with the
  matrix, sorted.

```python
import numpy as np
X = np.load("mean_embeddings.npy")
ids = open("mean_embeddings_ids.txt", encoding="utf-8").read().split()
sim = X @ X.T          # cosine similarity: vectors are already normalised
```

Identifiers follow `YEAR_Surname_Firstname_Title`, truncated. Year range 1603–1950.

## Provenance

`crazyjeannot/fr_literary_bge_base` applied to 512-token rolling windows with stride
464, named entities masked with a placeholder token, window vectors averaged per
novel. Produced by `src/get_embeddings.py`.

## Note on corpus state

These 15,162 novels are not the 10,898-novel curated corpus of the JOHD data paper.
563 of them predate 1800 and would be removed by that corpus's temporal cutoff. The
embedding set corresponds to an earlier pipeline state. All 1,810 novels of the
corrected adventure corpus are present here.

## Note on format

The original artefact was a Python pickle of a dict (`mean_embeddings_cache.pkl`,
float64, 125 MB). It was converted to `.npy` + an id list: pickles execute arbitrary
code on load and break across library versions, which makes them a poor archival
format. float32 halves the size with no meaningful loss for cosine similarity.
