#!/usr/bin/env python3
"""
Verification script for the corpus counts reported in the repository.

Runs three checks:
  1. Arithmetic of the unsupervised correction step (1770 -> 1810).
  2. Internal consistency of corpus_aventure_CORRECTED.csv.
  3. Overlap between the supervised output (1428) and the corrected
     corpus (1810). See DISCREPANCIES.md -- this check is expected to
     report a partial overlap, not a match.

Usage:  python checks/verify_counts.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SUP = ROOT / "data" / "01_supervised"
VAL = ROOT / "data" / "02_validation"
EMB = ROOT / "data" / "embeddings"

FAIL = []


def check(label, condition, detail=""):
    status = "OK  " if condition else "FAIL"
    if not condition:
        FAIL.append(label)
    print(f"  [{status}] {label}{('  -- ' + detail) if detail else ''}")


def normalise(title, n=30):
    """Loose key for cross-file matching.

    Titles are truncated to different lengths in different files, so we
    compare on a lowercase alphanumeric prefix rather than exact strings.
    """
    return re.sub(r"[^a-z0-9]", "", title.lower())[:n]


def main():
    corrected = pd.read_csv(VAL / "corpus_aventure_CORRECTED.csv")
    removed = pd.read_csv(VAL / "outliers_REMOVED.csv")
    added = pd.read_csv(VAL / "infiltrated_ADDED.csv")
    final_1428 = json.load(open(SUP / "corpus_final_aventures.json", encoding="utf-8"))

    print("\n1. Correction arithmetic")
    n_original = (corrected["source"] == "original").sum()
    n_added = (corrected["source"] != "original").sum()
    check("corrected corpus has 1810 rows", len(corrected) == 1810, f"got {len(corrected)}")
    check("89 novels removed as outliers", len(removed) == 89, f"got {len(removed)}")
    check("129 novels added as infiltrated", len(added) == 129, f"got {len(added)}")
    check("1770 - 89 + 129 == 1810", 1770 - len(removed) + len(added) == len(corrected))
    check("original + added == total", n_original + n_added == len(corrected),
          f"{n_original} + {n_added}")

    print("\n2. Internal consistency")
    added_titles = set(corrected.loc[corrected["source"] != "original", "title"])
    check("'added' rows match infiltrated_ADDED.csv", added_titles == set(added["title"]))
    check("no removed outlier survives in the corrected corpus",
          len(set(removed["title"]) & set(corrected["title"])) == 0)

    print("\n3. Embeddings coverage")
    ids = [line.strip() for line in open(EMB / "mean_embeddings_ids.txt", encoding="utf-8")]
    X = np.load(EMB / "mean_embeddings.npy")
    check("embedding matrix matches id list", X.shape[0] == len(ids),
          f"{X.shape} vs {len(ids)} ids")
    keys = {normalise(k) for k in ids}
    cov_corrected = sum(normalise(t) in keys for t in corrected["title"])
    check("every novel of the corrected corpus has an embedding",
          cov_corrected == len(corrected), f"{cov_corrected}/{len(corrected)}")

    print("\n4. Supervised output vs corrected corpus (see DISCREPANCIES.md)")
    A = {normalise(t) for t in final_1428}
    B = {normalise(t) for t in corrected["title"]}
    print(f"       supervised output ......... {len(final_1428)} titles")
    print(f"       corrected corpus .......... {len(corrected)} titles")
    print(f"       shared .................... {len(A & B)}")
    print(f"       only in supervised output . {len(A - B)}")
    print(f"       only in corrected corpus .. {len(B - A)}")
    print(f"       supervised titles with an embedding: {len(A & keys)}/{len(A)}")
    print("       -> a partial overlap is expected and documented; this is")
    print("          reported for transparency, not asserted as a failure.")

    print()
    if FAIL:
        print(f"{len(FAIL)} check(s) failed: {', '.join(FAIL)}")
        return 1
    print("All assertions passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
