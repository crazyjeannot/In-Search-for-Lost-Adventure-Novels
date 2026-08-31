# Known discrepancies

This file records inconsistencies between the released artefacts that were found
while assembling the repository. They are documented rather than hidden, because a
reader can reproduce every one of them in a few lines of pandas.

## 1. The two stages do not chain (blocking)

Stage 1 (supervised classification) outputs **1,428** novels, in
`data/01_supervised/corpus_final_aventures.json`. Stage 2 (unsupervised correction)
reports **1,770** novels as its input and **1,810** as its output.

These are not nested. Matching on a normalised title prefix:

| | count |
|---|---|
| shared between the two | 1,152 |
| only in the 1,428 supervised output | 253 |
| only in the 1,810 corrected corpus | 653 |
| supervised titles with no embedding at all | 253 |

So roughly 250 novels retrieved by the classifier never entered the validation stage,
and roughly 650 novels in the corrected corpus were not in the published classifier
output. An intermediate corpus state between the two stages appears to have been lost.

**What needs to happen:** identify which of the two counts the NLP4DH paper reports,
recover the intermediate state if possible, and either (a) restore the chain, or
(b) state explicitly in the README that the two stages were run on different corpus
states and that the link is not reconstructible.

Run `python checks/verify_counts.py` to reproduce these figures.

## 2. Off-by-one on the stage 2 input

`src/validate_aventure_unsupervised.py` reads a file named
`corpus_aventure_final_1771.csv`, but `RAPPORT_CORRECTION.md` reports 1,770 novels as
the input. One novel is unaccounted for, most likely one without an embedding. Minor,
but it should be explained in one sentence or corrected.

## 3. Four different counts circulate

| count | what it is | where |
|---|---|---|
| 1,428 | supervised classifier output | this repo; JOHD data paper |
| 1,770 / 1,771 | input to the unsupervised validation | stage 2 scripts |
| 1,810 | corrected corpus after graph refinement | this repo |
| ~1,100 | adventure flag in the corrected corpus release | Zenodo, September 2026 |

The JOHD data paper published 1,428 adventure and 830 detective novels; those figures
were computed on a pre-final corpus version and are superseded by the September 2026
Zenodo release. Whichever count the NLP4DH paper reports must be the one this
repository foregrounds, with the others presented as dated pipeline states.

## 4. Notebook duplicates resolved

Two pairs of near-identical notebooks existed. The retained versions:

- `notebooks/01_supervised_classification_5000feat.ipynb` (was `AVENTURES_BIS.ipynb`).
  Retained as primary because the deposited `.joblib` models are 5,000-feature models,
  which this notebook produces and `AVENTURES.ipynb` (1,000 features) does not.
- `notebooks/01b_supervised_classification_1000feat.ipynb` (was `AVENTURES.ipynb`),
  kept for the threshold-tuning and temporal analyses it alone contains.
- `notebooks/02_unsupervised_validation.ipynb` (was `VALIDATE_AVENTURE_UNSUPERVISED_.ipynb`).
  A second file, `VALIDATE_AVENTURE_UNSUPERVISED_CHAPITRES.ipynb`, was byte-identical
  in code and differed only in two rendered figures despite its name; it contained no
  *Chapitres* evaluation and was dropped.

Two pairs of redundant CSVs were also dropped in favour of their richer versions:
`outliers_aventure.csv` (superseded by `outliers_REMOVED.csv`) and
`infiltrated_random.csv` (superseded by `infiltrated_ADDED.csv`).

## 5. No Chapitres evaluation in the code

The 81% recall against the *Chapitres* benchmark, quoted in the JOHD paper, is not
computed anywhere in the released notebooks. If the NLP4DH paper also reports it, the
evaluation script is missing and must be added.
