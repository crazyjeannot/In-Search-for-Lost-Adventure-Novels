# Model card — adventure novel classifiers

Two binary classifiers that score a French novel for membership in the adventure
genre, trained on two independently labelled sources.

| | chapitres | letourneux |
|---|---|---|
| file | `clf_aventure_chapitres.joblib` | `clf_aventure_letourneux.joblib` |
| estimator | StandardScaler → SVC(kernel='linear', probability=True) | same |
| features | 5,000 most frequent word forms | 5,000 most frequent word forms |
| support vectors | 514 (281 negative / 233 positive) | 187 (107 / 80) |
| training source | *Chapitres* corpus, genre metadata | corpus after Letourneux's bibliography |

Both were produced by `notebooks/01_supervised_classification_5000feat.ipynb`.
Trained with scikit-learn 1.7.2; loading under a different minor version raises an
`InconsistentVersionWarning`, which is why `requirements.txt` pins the version.

## Stored object

Each file is a dict, not a bare estimator:

```python
{"pipeline": Pipeline, "feature_names": [...], "source_name": str,
 "kernel": "linear", "n_features": 5000}
```

## Usage

```python
import joblib, pandas as pd

bundle = joblib.load("models/clf_aventure_chapitres.joblib")
pipeline, features = bundle["pipeline"], bundle["feature_names"]

# X: DataFrame of raw word counts, one row per novel, columns = word forms
X = X.reindex(columns=features, fill_value=0)

proba = pipeline.predict_proba(X)[:, 1]   # P(adventure)
```

Column alignment matters: `reindex` on `feature_names` is required, since the models
were trained on a specific ordered vocabulary.

## Intended use and limits

Intended for retrieving adventure fiction in large, noisy French digitised
collections between roughly 1800 and 1950, as one stage of a pipeline whose second
stage corrects its output.

Not intended as a genre oracle. The models operate on lexical frequency alone, are
sensitive to OCR noise and to period-specific vocabulary, and inherit whatever
generic boundaries their training sources drew — two labelled sources were used
precisely because those boundaries differ. A probability threshold of 0.5 was used
for the main run; sensitivity to thresholds between 0.6 and 0.9 is examined in
`notebooks/01b_supervised_classification_1000feat.ipynb`.
