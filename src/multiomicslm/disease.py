"""Fit and apply disease classifiers to full-panel proteomic and metabolomic tables."""

import argparse
from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

from .model import DownstreamAdapter, load_pretrained


ASSAYS = (("protein", "proteins.csv.gz"), ("metabolite", "metabolites.csv.gz"))
OUTCOMES = ("diabetes", "hypertension")


def read_table(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    ids = [name for name in header if name in ("sample_id", "eid")]
    if len(ids) != 1 or header[0] != ids[0] or len(set(header)) != len(header):
        raise ValueError(f"{path.name} requires a unique eid or sample_id in its first column and unique feature names")
    key = ids[0]
    frame = pd.read_csv(path, dtype={key: str}, keep_default_na=False, na_values=[""])
    if frame[key].isna().any() or frame[key].str.strip().eq("").any() or frame[key].duplicated().any():
        raise ValueError(f"{path.name} must contain one nonempty identifier per row")
    return frame.set_index(key).rename_axis("sample_id")


def assay_schema(dimensions):
    config = json.loads(Path(__file__).with_name("feature_schema.json").read_text(encoding="utf-8"))
    result = {}
    for assay, _ in ASSAYS:
        names = config[assay + "_features"]
        if len(names) != dimensions[assay] or len(set(names)) != len(names):
            raise ValueError(f"The {assay} template is inconsistent with the pretrained model")
        result[assay] = names
    return result


def read_assays(folder, people, dimensions, scales=None, train=None):
    schema = assay_schema(dimensions)
    fitted = {} if scales is None else scales
    arrays = []
    for assay, filename in ASSAYS:
        columns = schema[assay]
        frame = read_table(folder / filename)
        if list(frame.columns) != columns:
            raise ValueError(f"{filename} must contain all {len(columns)} {assay} columns in model order")
        if scales is not None and scales[assay]["columns"] != columns:
            raise ValueError(f"The saved classifiers use a different {assay} template")
        values = frame.reindex(people.index).to_numpy(dtype=np.float32)
        if np.isinf(values).any() or (assay == "metabolite" and (values < 0).any()):
            raise ValueError(f"Invalid {assay} measurements")
        if assay == "metabolite":
            values = np.log1p(values)
        observed = np.isfinite(values)
        if scales is None:
            if not observed[train].any(axis=0).all():
                raise ValueError(f"A {assay} variable has no training observations")
            mean = np.nanmean(values[train], axis=0)
            deviation = np.nanstd(values[train], axis=0)
            fitted[assay] = {"columns": columns, "mean": torch.from_numpy(mean),
                             "scale": torch.from_numpy(np.where(deviation > 1e-6, deviation, 1.0))}
        entry = fitted[assay]
        normalized = (values - entry["mean"].numpy()) / entry["scale"].numpy()
        arrays.append((torch.from_numpy(np.where(observed, normalized, 0.0)),
                       torch.from_numpy(observed)))
    if not (arrays[0][1].any(1) | arrays[1][1].any(1)).all():
        raise ValueError("Each participant needs at least one measured assay variable")
    return arrays, fitted


@torch.no_grad()
def encode(model, assays, device, batch_size):
    """Cache encoder outputs and the residual inputs to the two pretrained gates."""
    adapter = DownstreamAdapter(model, frozen=True).to(device).eval()
    protein, metabolite = assays
    def pool_present(values, mask, assay):
        present = mask.any(1)
        pooled = values.new_zeros(len(values), model.config.HIDDEN_DIM)
        if present.any():
            pooled[present] = adapter._pooled(values[present], mask[present].float(), assay)[0]
        return pooled, present
    residuals = {}
    def capture(name):
        def hook(module, inputs):
            residuals[name] = inputs[0]
        return hook
    handles = [getattr(model.fusion, name + "_gate").register_forward_pre_hook(capture(name))
               for name in ("protein", "metabolite")]
    blocks = []
    try:
        for start in range(0, len(protein[0]), batch_size):
            batch = slice(start, start + batch_size)
            p, hp = pool_present(protein[0][batch].to(device), protein[1][batch].to(device), "protein")
            m, hm = pool_present(metabolite[0][batch].to(device), metabolite[1][batch].to(device), "metabolite")
            adapter._enriched(p, m, hp.float(), hm.float())
            both = (hp & hm)[:, None]
            blocks.append(torch.stack((p, m, residuals["protein"] * both, residuals["metabolite"] * both), 1))
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(blocks)


class DiseaseModel(nn.Module):
    def __init__(self, backbone, mode):
        super().__init__()
        self.protein_gate = deepcopy(backbone.fusion.protein_gate)
        self.metabolite_gate = deepcopy(backbone.fusion.metabolite_gate)
        for layer in (self.protein_gate, self.metabolite_gate):
            layer.requires_grad_(mode == "gates")
        self.head = nn.Linear(2 * backbone.config.HIDDEN_DIM, 1)

    def forward(self, data):
        p, m, pdiff, mdiff = data.unbind(1)
        features = torch.cat((p + self.protein_gate(pdiff) * pdiff,
                              m + self.metabolite_gate(mdiff) * mdiff), 1)
        return self.head(features).squeeze(-1)


def split_rows(people):
    if "split" not in people or set(people["split"]) != {"train", "validation", "test"}:
        raise ValueError("Supply train, validation and test in the split column")
    return {label: np.flatnonzero(people["split"].to_numpy() == label)
            for label in ("train", "validation", "test")}


def labels(people, name, splits):
    y = people[name].to_numpy()
    if not np.isin(y, [0, 1]).all() or any(len(np.unique(y[idx])) != 2 for idx in splits.values()):
        raise ValueError(f"Both classes for {name} must occur in every split")
    return y.astype(np.float32)


def fit_one(backbone, features, response, splits, args):
    device = features.device
    model = DiseaseModel(backbone, args.mode).to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    y = torch.from_numpy(response).to(device)
    train = torch.as_tensor(splits["train"], device=device)
    valid = torch.as_tensor(splits["validation"], device=device)
    test = torch.as_tensor(splits["test"], device=device)
    order_generator = torch.Generator().manual_seed(args.seed)
    best_loss, best_state, best_epoch = float("inf"), None, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=order_generator).to(device)
        for rows in train[order].split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(features[rows]), y[rows])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = F.binary_cross_entropy_with_logits(model(features[valid]), y[valid]).item()
        if validation < best_loss:
            best_loss, best_epoch = validation, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise ValueError("Validation loss was nonfinite")
    model.load_state_dict(best_state)
    with torch.no_grad():
        probabilities = model(features[test]).sigmoid().cpu().numpy()
    truth = response[splits["test"]]
    metrics = {"test_n": len(truth), "test_cases": int(truth.sum()), "selected_epoch": best_epoch,
               "auroc": float(roc_auc_score(truth, probabilities)),
               "average_precision": float(average_precision_score(truth, probabilities))}
    return best_state, probabilities, metrics


def run(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was selected and PyTorch could not access a CUDA device")
    # The scaled-dot-product path supports memory-efficient attention on full panels.
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    backbone, info = load_pretrained(args.weights_dir)
    dims = {"protein": backbone.config.N_PROTEINS, "metabolite": backbone.config.N_METABOLITES}
    people = read_table(args.cohort / "participants.csv")
    if args.command == "fit":
        if args.output.exists():
            raise ValueError("Use a new output directory")
        splits = split_rows(people)
        targets = {name: labels(people, name, splits) for name in OUTCOMES}
        arrays, scales = read_assays(args.cohort, people, dims, train=splits["train"])
        features = encode(backbone, arrays, device, args.batch_size)
        predictions = pd.DataFrame(index=people.index[splits["test"]])
        payload = {"mode": args.mode, "checkpoint_sha256": info["checkpoint_sha256"],
                   "scales": scales, "models": {}}
        scores = {}
        for name in OUTCOMES:
            state, prediction, scores[name] = fit_one(backbone, features, targets[name], splits, args)
            payload["models"][name] = state
            predictions[name + "_probability"] = prediction
        args.output.mkdir(parents=True)
        torch.save(payload, args.output / "classifiers.pt")
        predictions.to_csv(args.output / "test_predictions.csv")
        (args.output / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
        print(json.dumps(scores, indent=2))
        return
    payload = torch.load(args.classifiers, map_location="cpu", weights_only=True)
    if info["checkpoint_sha256"] != payload["checkpoint_sha256"]:
        raise ValueError("The classifiers require the same pretrained checkpoint used for fitting")
    if args.split != "all":
        people = people.loc[people["split"] == args.split]
    if people.empty:
        raise ValueError("No participants selected")
    arrays, _ = read_assays(args.cohort, people, dims, scales=payload["scales"])
    features = encode(backbone, arrays, device, args.batch_size)
    predictions = pd.DataFrame(index=people.index)
    with torch.no_grad():
        for name, state in payload["models"].items():
            model = DiseaseModel(backbone, payload["mode"]).to(device).eval()
            model.load_state_dict(state, strict=True)
            predictions[name + "_probability"] = model(features).sigmoid().cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, mode="x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="Train two classifiers and evaluate the held-out test rows")
    predict = commands.add_parser("predict", help="Apply saved classifiers to assay measurements")
    for p in (fit, predict):
        p.add_argument("--weights-dir", type=Path, required=True)
        p.add_argument("--cohort", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        p.add_argument("--batch-size", type=int, default=2, help="Maximum participants per encoder batch")
        p.add_argument("--threads", type=int, default=4, help="Number of CPU threads")
        p.add_argument("--seed", type=int, default=42)
    fit.add_argument("--mode", choices=("gates", "frozen"), default="gates")
    fit.add_argument("--epochs", type=int, default=15)
    fit.add_argument("--lr", type=float, default=0.001)
    predict.add_argument("--classifiers", type=Path, required=True)
    predict.add_argument("--split", choices=("all", "train", "validation", "test"), default="all")
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1 or (args.command == "fit" and
                                                  (args.epochs < 1 or not 0 < args.lr < float("inf"))):
        parser.error("Use positive finite training and batch settings")
    run(args)


if __name__ == "__main__":
    main()
