"""Evaluate three classical molecular completion models on a split cohort."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .cohort import normalized_assay, read_table
from .metrics import paired_bootstrap, sufficient
from .models import (
    conditional_gaussian, conditional_ppca, fit_metabolite_reference,
    fit_protein_reference, fit_protein_to_metabolite_reference,
)


def comparison(truth, scored_masks, predictions, repeats, seed):
    scores, controls = [], []
    for mask, predicted in zip(scored_masks, predictions):
        if not mask.any():
            raise ValueError("No observed test values selected for scoring")
        scores.append(sufficient(truth, predicted, mask))
        controls.append(sufficient(truth, np.zeros_like(truth), mask))
    point, control, draws = paired_bootstrap(np.stack(scores), np.stack(controls), repeats, seed)
    rows = {}
    for i, metric in enumerate(("R2", "RMSE", "MAE")):
        paired = draws[:, i]
        finite = paired[np.isfinite(paired)]
        model_value, mean_value = float(point[:, i].mean()), float(control[:, i].mean())
        defined = np.isfinite(model_value) and np.isfinite(mean_value)
        rows[metric] = {
            "model": model_value if defined else None,
            "training_mean": mean_value if defined else None,
            "difference": model_value - mean_value if defined else None,
            "difference_ci95": np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
            "valid_draws": len(finite),
        }
    return {"test_samples": len(truth), "mask_replicates": len(scores),
            "targets_per_replicate": [int(mask.sum()) for mask in scored_masks], "metrics": rows}


def evaluate(folder, seed, repeats):
    people = read_table(folder, "participants")
    if set(people["split"]) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation and test in the split column")
    proteins, pm = normalized_assay(read_table(folder, "proteins"), people, False)
    metabolites, mm = normalized_assay(read_table(folder, "metabolites"), people, True)
    split = people["split"].to_numpy()

    def groups(eligible):
        masks = [eligible & (split == value) for value in ("train", "validation", "test")]
        if not all(mask.any() for mask in masks):
            raise ValueError("Each split must contain eligible participants for the selected task")
        return masks

    results = {}
    for label, values, observed in (("protein_ppca", proteins, pm), ("metabolite_gaussian", metabolites, mm)):
        train, validation, test = groups(observed.any(axis=1))
        if label == "protein_ppca":
            model = fit_protein_reference(values[train], values[validation], observed[validation], seed)
            parameter = {"rank": model.rank}
            predict = conditional_ppca
        else:
            model, _, diagnostics = fit_metabolite_reference(values[train], observed[train])
            parameter = {"em_iterations": len(diagnostics["history"])}
            predict = conditional_gaussian
        truth, seen = values[test], observed[test]
        rng = np.random.default_rng(seed + 1)
        hidden = [seen & (rng.random(seen.shape) < 0.10) for _ in range(3)]
        estimates = [predict(model, truth, seen & ~mask) for mask in hidden]
        results[label] = {**parameter, **comparison(truth, hidden, estimates, repeats, seed + 2)}

    train, validation, test = groups(pm.any(axis=1) & mm.any(axis=1))
    model, _ = fit_protein_to_metabolite_reference(
        proteins[train], metabolites[train], mm[train],
        proteins[validation], metabolites[validation], mm[validation])
    results["protein_to_metabolite_ridge"] = {
        "alpha": model.alpha, **comparison(metabolites[test], [mm[test]], [model.predict(proteins[test])],
                                           repeats, seed + 2)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON results file")
    parser.add_argument("--seed", type=int, default=7319)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    if args.bootstrap < 1 or args.seed < 0:
        parser.error("Use a positive bootstrap count and a nonnegative seed")
    with threadpool_limits(limits=1):
        results = evaluate(args.cohort, args.seed, args.bootstrap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for method, result in results.items():
        print(f"{method}   n={result['test_samples']}   RMSE={result['metrics']['RMSE']['model']:.3f}")


if __name__ == "__main__":
    main()
