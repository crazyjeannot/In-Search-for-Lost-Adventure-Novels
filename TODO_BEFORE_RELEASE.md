# Before this repository is deposited

Three blocking items, then a short list of tidying.

## Blocking

1. **Resolve the 1,428 / 1,810 discrepancy.** See `DISCREPANCIES.md` §1. Decide
   whether to restore the chain or to document the break explicitly. Nothing else
   matters until this is settled.

2. **Settle the rights on the Letourneux matrix.** See `RIGHTS.md`. If redistribution
   is not clearly permitted, remove `data/01_supervised/LETOURNEUX_corpus_20000.csv`
   and rely on the `.joblib` model alone.

3. **Align the headline count with the NLP4DH paper.** Whatever number the paper
   reports must be the number this repository presents as its result.

## Tidying

4. Add `fig.write_image(...)` alongside the two `pio.write_html(...)` calls in
   `notebooks/02_unsupervised_validation.ipynb` (around the phase-1 and phase-2 graph
   cells). The network figure in the paper was exported by hand from the HTML and is
   currently not reproducible from the code.

5. Replace the hard-coded absolute path in the supervised notebooks
   (`/home/crazyjeannot/Documents/master/M2/dev_master_thesis/meta_data/corpus.csv`)
   with a relative path under `data/`.

6. Decide whether to deposit `mfw_GALLICA_20000.csv` and `CHAPITRES_corpus_20000.csv`
   on Zenodo, or to state that the training stage is not re-runnable from scratch.
   See `data/01_supervised/MISSING_DATA.md`.

7. Add a Chapitres evaluation script if the paper reports the 81% figure.

8. Fill in the placeholders in `CITATION.cff` (ORCID, ACL Anthology URL, DOI) once the
   proceedings are online.

9. Consider stripping the large plotly outputs from
   `01b_supervised_classification_1000feat.ipynb` (~40 MB) if repository size matters.
