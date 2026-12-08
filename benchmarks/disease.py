"""Fit validation-selected logistic models for binary outcomes from two assays."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from .cohort import normalized_assay, read_table


def evaluate(folder, outcomes):
    people = read_table(folder, "participants")
    split = people["split"].to_numpy()
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("The cohort must include train, validation and test splits")
    p, pm = normalized_assay(read_table(folder, "proteins"), people, False)
    m, mm = normalized_assay(read_table(folder, "metabolites"), people, True)
    x = np.column_stack((p, m, pm, mm))
    train, validation, test = (split == s for s in ("train", "validation", "test"))
    predictions = pd.DataFrame(index=people.index[test])
    metrics = {}
    for name in outcomes:
        y = pd.to_numeric(people[name], errors="raise").to_numpy()
        if any(set(y[part]) != {0, 1} for part in (train, validation, test)):
            raise ValueError(f"Each split needs both binary classes for {name}")
        best, best_score = None, (-np.inf, -np.inf)
        for c in (0.01, 0.1, 1.0):
            candidate = LogisticRegression(C=c, max_iter=1500, solver="lbfgs").fit(x[train], y[train])
            proba = candidate.predict_proba(x[validation])[:, 1]
            score = roc_auc_score(y[validation], proba), average_precision_score(y[validation], proba)
            if score > best_score:
                best, best_score = candidate, score
        proba = best.predict_proba(x[test])[:, 1]
        predictions[name + "_probability"] = proba
        metrics[name] = {
            "C": best.C, "test_samples": int(test.sum()), "test_cases": int(y[test].sum()),
            "AUROC": float(roc_auc_score(y[test], proba)),
            "average_precision": float(average_precision_score(y[test], proba)),
            "Brier": float(brier_score_loss(y[test], proba)),
        }
    return predictions, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--outcomes", nargs="+", default=["diabetes", "hypertension"])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        frame, metrics = evaluate(args.cohort, args.outcomes)
    args.output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(args.output / "test_predictions.csv", index_label="sample_id")
    result = json.dumps(metrics, indent=2, allow_nan=False)
    (args.output / "test_metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
