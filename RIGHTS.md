# Rights and attribution

## Gallica

All corpus material derives from Gallica. Every reuse must carry:

> Source gallica.bnf.fr / Bibliothèque nationale de France

together with a link to Gallica's conditions of use.

## Code and derived tables

- Code (`src/`, `notebooks/`, `checks/`): MIT.
- Derived tables (`data/01_supervised/corpus_final_aventures.json`,
  `data/02_validation/*.csv`) and embeddings: CC-BY-4.0, with the Gallica attribution
  above.
- Models (`models/*.joblib`): MIT. They encode learned coefficients over a word list,
  not the training texts.

## Unresolved: the Letourneux matrix

`data/01_supervised/LETOURNEUX_corpus_20000.csv` is a document-term matrix (101 novels
× 20,000 word forms) built from a corpus assembled on the basis of Matthieu
Letourneux's bibliographic work on adventure fiction. It is not original material of
this project.

A word-frequency matrix is generally considered a non-expressive derivative and is
usually distributable where the underlying text is not. That is a defensible position
but it is not a permission. Before deposit, confirm with the rights holder that
redistribution is acceptable, or remove the file — the trained
`clf_aventure_letourneux.joblib` model makes the classifier usable without it.

The same question applies to `CHAPITRES_corpus_20000.csv` if it is ever deposited.
The *Chapitres* corpus itself is openly available (https://doi.org/10.5281/zenodo.7446728)
and led by Aude Leblond (ANR Chapitres), which makes that case simpler.
