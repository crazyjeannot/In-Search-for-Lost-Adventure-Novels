# Not included

Two document-term matrices used by the supervised notebooks are absent, for size
reasons:

- `mfw_GALLICA_20000.csv` — the Gallica corpus as raw counts over the 20,000 most
  frequent word forms. This is the matrix the classifiers are applied to.
- `CHAPITRES_corpus_20000.csv` — the same representation for the *Chapitres* training
  corpus.

`LETOURNEUX_corpus_20000.csv` (101 novels × 20,000 forms) **is** included, subject to
the rights question in `RIGHTS.md`.

## Consequences

The training stage cannot be re-run from scratch from this repository alone. The
trained models in `models/` can still be applied to any comparable count matrix — see
`models/MODEL_CARD.md`.

## Rebuilding them

Both matrices are produced by `create_dataframe_from_vocabulary()` in the supervised
notebooks, which counts a fixed ordered vocabulary over a folder of plain-text novels.
Given the corpus and the vocabulary list, they are reconstructible.

## Decision needed

Either deposit both on Zenodo alongside the corpus, or state in the README that stage
1 is verifiable but not re-runnable. Depositing them is preferable: they are derived
frequency tables, they are far smaller than the full texts, and they are the only
missing link in an otherwise complete chain.
