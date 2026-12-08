"""Probabilistic PCA, Gaussian conditioning and multioutput ridge regression."""
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve, svd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

NOISE_FLOOR = 1e-6


def positive_covariance(covariance, floor=1e-6):
    """Enforce a positive covariance eigenvalue floor in standardized units."""
    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
    return (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T


def mask_groups(observed):
    packed = np.packbits(observed, axis=1)
    _, inverse = np.unique(packed, axis=0, return_inverse=True)
    order = np.argsort(inverse, kind='stable')
    boundaries = np.flatnonzero(np.diff(inverse[order])) + 1
    return [ix for ix in np.split(order, boundaries)]


def expectation_moments(values, observed, mean, covariance, groups=None):
    """Accumulate expected sufficient statistics for partially observed rows."""
    groups = mask_groups(observed) if groups is None else groups
    completed = np.asarray(values, dtype=np.float64).copy()
    uncertainty = np.zeros_like(covariance, dtype=np.float64)
    precision = np.linalg.inv(covariance)
    for ix in groups:
        seen = observed[ix[0]].astype(bool)
        missing = ~seen
        if not missing.any():
            continue
        conditional_covariance = solve(
            precision[np.ix_(missing, missing)], np.eye(int(missing.sum())),
            assume_a='pos')
        conditional_mean = np.broadcast_to(mean[missing], (len(ix), int(missing.sum()))).copy()
        if seen.any():
            coefficients = -conditional_covariance @ precision[np.ix_(missing, seen)]
            conditional_mean += (values[np.ix_(ix, np.flatnonzero(seen))] - mean[seen]) @ coefficients.T
        completed[np.ix_(ix, np.flatnonzero(missing))] = conditional_mean
        uncertainty[np.ix_(missing, missing)] += len(ix) * conditional_covariance
    first = completed.mean(axis=0)
    second = (completed.T @ completed + uncertainty) / len(values)
    return first, second


def fit_gaussian_em(values, observed, initialization, max_iter=50, tolerance=1e-5,
                    covariance_floor=1e-6):
    mean = initialization.location_.copy()
    covariance = positive_covariance(initialization.covariance_, covariance_floor)
    groups = mask_groups(observed)
    history = []
    for iteration in range(1, max_iter + 1):
        first, second = expectation_moments(values, observed, mean, covariance, groups)
        next_covariance = positive_covariance(second - np.outer(first, first), covariance_floor)
        covariance_change = np.linalg.norm(next_covariance-covariance) / max(np.linalg.norm(covariance), 1e-12)
        mean_change = np.linalg.norm(first-mean) / max(np.sqrt(len(mean)), np.linalg.norm(mean))
        history.append({'iteration': iteration, 'relative_covariance_change': float(covariance_change),
                        'scaled_mean_change': float(mean_change)})
        mean, covariance = first, next_covariance
        if max(covariance_change, mean_change) < tolerance:
            break
    model = SimpleNamespace(location_=mean, covariance_=covariance,
                            precision_=np.linalg.inv(covariance), n_features_in_=values.shape[1])
    return model, {'converged': bool(max(covariance_change, mean_change) < tolerance),
                   'history': history, 'max_iter': max_iter, 'tolerance': tolerance,
                   'covariance_eigenvalue_floor': covariance_floor, 'unique_observation_patterns': len(groups)}



def conditional_gaussian(model, values, observed):
    """Estimate unobserved features conditional on each row's available measurements."""
    output = np.broadcast_to(model.location_, values.shape).copy()
    for rows in mask_groups(observed):
        visible = observed[rows[0]]
        missing = ~visible
        if missing.any() and visible.any():
            precision = model.precision_
            coefficients = -solve(precision[np.ix_(missing, missing)], precision[np.ix_(missing, visible)],
                                  assume_a="pos")
            centered = values[np.ix_(rows, np.flatnonzero(visible))] - model.location_[visible]
            output[np.ix_(rows, np.flatnonzero(missing))] += centered @ coefficients.T
    return output


def fit_protein_reference(train, validation, observed, seed):
    """Select a PPCA rank on three fixed masks of observed validation measurements."""
    n, width = train.shape
    ranks = [r for r in (1, 2, 3, 4, 8, 16, 32, 64, 128, 256) if r < min(width, n)]
    if not ranks or not np.isfinite(train).all():
        raise ValueError("PPCA needs at least two features and two finite training rows")
    mean = train.mean(axis=0)
    centered = train - mean
    if width > n:
        _, singular_values, rows = svd(centered, full_matrices=False)
        eigenvalues = singular_values**2 / (n - 1)
        components = rows.T
    else:
        eigenvalues, vectors = eigh(centered.T @ centered / (n - 1))
        eigenvalues = np.maximum(eigenvalues[::-1], 0)
        components = vectors[:, ::-1]
    masks = [observed & (np.random.default_rng(seed+i).random(validation.shape) < 0.1) for i in range(3)]
    total = sum(mask.sum() for mask in masks)
    if not total:
        raise ValueError("No eligible validation targets")
    best_score, best_model = np.inf, None
    for rank in ranks:
        noise = max(eigenvalues[rank:].sum() / (width - rank), NOISE_FLOOR)
        loadings = components[:, :rank] * np.sqrt(np.maximum(eigenvalues[:rank] - noise, 0))
        model = SimpleNamespace(mean=mean, loadings=loadings, noise=noise, rank=rank)
        squared_error = 0.0
        for hidden in masks:
            predicted = conditional_ppca(model, validation, observed & ~hidden)
            squared_error += np.square(predicted[hidden] - validation[hidden]).sum()
        if squared_error / total < best_score:
            best_score, best_model = squared_error / total, model
    return best_model


def conditional_ppca(model, values, observed):
    """Compute the conditional mean of the full feature vector for each row."""
    output = np.empty_like(values)
    identity = model.noise * np.eye(model.rank)
    for i, visible in enumerate(observed):
        weights = model.loadings[visible]
        centered = values[i, visible] - model.mean[visible]
        gram = weights.T @ weights + identity
        latent = cho_solve(cho_factor(gram), weights.T @ centered)
        output[i] = model.mean + model.loadings @ latent
    return output


def fit_metabolite_reference(train, observed):
    """Initialize Gaussian EM with a shrinkage covariance on mean-filled training rows."""
    seen = np.asarray(observed, dtype=bool)
    train, seen = train[seen.any(1)], seen[seen.any(1)]
    if len(train) < 2 or not seen.any(axis=0).all():
        raise ValueError("Each metabolite needs observed training values")
    means = np.where(seen, train, 0.0).sum(axis=0) / seen.sum(axis=0)
    start = LedoitWolf().fit(np.where(seen, train, means))
    model, diagnostics = fit_gaussian_em(train, seen, start)
    if not diagnostics["converged"]:
        raise RuntimeError("Gaussian EM did not converge within 50 iterations")
    return model, start, diagnostics


def fit_protein_to_metabolite_reference(protein, metabolite, targets_observed,
                                         validation_protein, validation_truth, validation_observed):
    """Fit ridge regressions to observed training targets and select one penalty on validation."""
    observed = np.asarray(targets_observed, dtype=bool)
    validation_observed = np.asarray(validation_observed, dtype=bool)
    y_val = validation_truth[validation_observed]
    denominator = ((y_val - y_val.mean())**2).sum() if len(y_val) else 0
    if denominator <= 1e-12 or observed.sum(axis=0).min() < 2:
        raise ValueError("Each target needs two training measurements and validation targets must vary")

    alphas = (1., 10., 100., 1000., 1e4, 1e5, 1e6)
    n, targets = metabolite.shape
    kernel = protein @ protein.T
    cross_kernel = validation_protein @ protein.T
    dual = np.zeros((len(alphas), n, targets))
    intercepts = np.zeros((len(alphas), targets))
    for columns in mask_groups(observed.T):
        rows = np.flatnonzero(observed[:, columns[0]])
        group_kernel = kernel[np.ix_(rows, rows)]
        kmean = group_kernel.mean(axis=0)
        centered = group_kernel - kmean[:, None] - kmean + kmean.mean()
        eigenvalues, vectors = eigh(centered)
        eigenvalues = np.maximum(eigenvalues, 0)
        response = metabolite[np.ix_(rows, columns)]
        mean = response.mean(axis=0)
        projected = vectors.T @ (response - mean)
        for i, alpha in enumerate(alphas):
            beta = vectors @ (projected / (eigenvalues[:, None] + alpha))
            beta -= beta.mean(axis=0)
            dual[i][np.ix_(rows, columns)] = beta
            intercepts[i, columns] = mean - kmean @ beta

    candidates = []
    for i, alpha in enumerate(alphas):
        residual = (cross_kernel @ dual[i] + intercepts[i])[validation_observed] - y_val
        candidates.append(dict(alpha=alpha, validation_R2=float(1.0 - residual @ residual / denominator)))
    best = max(range(len(alphas)), key=lambda i: candidates[i]["validation_R2"])
    model = Ridge(alpha=alphas[best])
    model.coef_ = dual[best].T @ protein
    model.intercept_ = intercepts[best]
    model.n_features_in_ = protein.shape[1]
    return model, candidates
