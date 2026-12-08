# Statistical benchmarks

Run these CPU examples from the repository root after installing the package. Both commands use the included [synthetic cohort](../examples/README.md) and its predefined training, validation and test groups. The protein and metabolite tables contain the full 2,923- and 249-feature input panels. Both benchmarks use all measured columns.

```bash
python -m benchmarks.completion --cohort examples/cohort --output runs/completion.json --bootstrap 500
python -m benchmarks.disease --cohort examples/cohort --output runs/logistic
```

## Molecular completion

The program fits centering and scaling parameters on observed training values, retaining signed proteins and applying `log1p` to nonnegative metabolites.

- **Protein completion.** Probabilistic principal component analysis models the protein covariance. Training means fill missing training cells before covariance estimation. Validation error selects the latent rank. Test predictions condition on the remaining visible proteins.
- **Metabolite completion.** A multivariate Gaussian model uses expectation maximization on observed training metabolites, initialized by a shrinkage covariance fitted after filling missing training values with their feature means. Test predictions condition on the visible metabolites.
- **Protein-to-metabolite prediction.** A separate ridge regression for each metabolite uses every paired training participant with an observed value for that metabolite. Validation R² selects the penalty. The fitted model takes only protein measurements as input and predicts observed metabolites in paired test samples.

Within each assay, three random masks each hide 10% of observed test values in expectation. Each model and its training-mean comparator use identical targets. The JSON file contains pooled R², RMSE and MAE in standardized units, averaged across masks, and 95% percentile intervals for paired metric differences. Bootstrap draws resample test participants jointly across methods and masks.

## Disease prediction

Logistic regression uses standardized protein and metabolite values alongside their observation indicators. Validation AUROC, followed by average precision to resolve ties, selects the regularization strength. The output directory contains held-out probabilities in `test_predictions.csv` and AUROC, average precision and Brier score for each disease in `test_metrics.json`. Use `--outcomes` to specify binary outcome columns for another input cohort.
