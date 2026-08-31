# In Search of Lost Adventure Novels — code and data

Supporting materials for:

> Barré, J. (2026). In Search of Lost Adventure Novels: Supervised Genre Retrieval
> and Corpus Refinement in Gallica. *Proceedings of the 6th International Conference
> on Natural Language Processing for the Digital Humanities (NLP4DH)*.
> Association for Computational Linguistics, San Diego, CA, USA.

This repository contains the classifiers, derived corpora, document embeddings and
analysis notebooks behind the paper. It does **not** contain the novels themselves:
the full-text corpus is deposited separately (see *Related deposits*).

> **Status: draft, not yet ready for deposit.**
> Three items must be settled before this is released publicly. They are listed in
> `TODO_BEFORE_RELEASE.md`, and the most important one is described in
> `DISCREPANCIES.md`. Please read that file first.

---

## Repository layout

```
data/
  01_supervised/      output of the supervised classification stage
  02_validation/      output of the unsupervised graph-based correction stage
  embeddings/         mean document embeddings for 15,162 novels
models/               the two trained SVC classifiers
notebooks/            the analysis notebooks, as run
src/                  standalone scripts (embedding extraction, validation)
figures/              figures produced by the notebooks
checks/               verification script for all counts reported below
```

## The two stages

**Stage 1 — supervised retrieval.** A linear SVC over most-frequent-word counts is
trained on two independently labelled sources (the *Chapitres* corpus and a corpus
assembled from Letourneux's bibliography of adventure fiction), then applied to
Gallica. Output: `data/01_supervised/corpus_final_aventures.json`, **1,428 novels**.

**Stage 2 — unsupervised correction.** Novels are embedded with a fine-tuned
literary sentence encoder, a *k*-NN cosine similarity graph is built, and the corpus
is corrected in two directions: adventure novels weakly connected to the rest of the
genre are dropped, and non-adventure novels whose neighbourhood is overwhelmingly
adventure are added. Output: `data/02_validation/corpus_aventure_CORRECTED.csv`,
**1,810 novels**.

```
1,770  input to stage 2
  -89  outliers removed        (data/02_validation/outliers_REMOVED.csv)
 +129  infiltrated added       (data/02_validation/infiltrated_ADDED.csv)
-----
1,810  corrected corpus
```

Mean intra-corpus cosine similarity rises from 0.789 to 0.805 and homophily from
0.754 to 0.765 after correction (`data/02_validation/RAPPORT_CORRECTION.md`).

**The two stages do not currently chain.** Stage 1 outputs 1,428 novels; stage 2
takes 1,770 as input. See `DISCREPANCIES.md`.

## Verifying the counts

```bash
pip install -r requirements.txt
python checks/verify_counts.py
```

This re-derives every count quoted above from the released files and reports the
overlap between the two stages.

## Models

`models/clf_aventure_chapitres.joblib` and `models/clf_aventure_letourneux.joblib`.
Both are 5,000-feature linear SVCs with probability calibration enabled. See
`models/MODEL_CARD.md` for details and a usage example. They can be applied to a new
document-term matrix without redistributing the training matrices.

## Embeddings

`data/embeddings/mean_embeddings.npy` — a 15,162 × 1,024 float32 matrix of mean
document embeddings, row-aligned with `mean_embeddings_ids.txt`. Vectors are
L2-normalised, so cosine similarity is a dot product.

Produced with [`crazyjeannot/fr_literary_bge_base`](https://huggingface.co/crazyjeannot/fr_literary_bge_base)
over 512-token rolling windows (stride 464), with named entities masked, then
averaged per novel. See `src/get_embeddings.py`.

Note that these 15,162 novels are a **different corpus state** from the 10,898-novel
curated corpus of the JOHD data paper: the embedding set predates the pre-1800
temporal cutoff and part of the deduplication (563 of its novels are pre-1800).

## Missing inputs

Two document-term matrices are too large to include and are not currently deposited:
`mfw_GALLICA_20000.csv` and `CHAPITRES_corpus_20000.csv`. Without them the training
stage cannot be re-run from scratch, though the released `.joblib` models can be
applied directly. See `data/01_supervised/MISSING_DATA.md`.

## Related deposits

- Curated corpus (10,898 novels): https://doi.org/10.5281/zenodo.20233178
- Curation pipeline: https://doi.org/10.5281/zenodo.21508679
- Data paper: Barré, J. (2026). Hors d'usage: Curated French Fiction from Gallica,
  1800–1950. *Journal of Open Humanities Data*, 12. https://doi.org/10.5334/johd.597
- Upstream collection: Langlais, P.-C. *Fictions littéraires de Gallica*.

## Licence and attribution

Code: MIT. Derived data tables: CC-BY-4.0. Both require the Gallica attribution:

> Source gallica.bnf.fr / Bibliothèque nationale de France

`data/01_supervised/LETOURNEUX_corpus_20000.csv` is derived from third-party material
and its redistribution status is **unresolved** — see `RIGHTS.md`.
