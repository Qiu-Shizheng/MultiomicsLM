"""Train a small encoder from scratch on complete assay templates from the synthetic cohort."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the example and its model")
    parser.add_argument("--cohort", type=Path, default=root / "examples/cohort")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    args = parser.parse_args()
    schema_file = root / "src/multiomicslm/feature_schema.json"
    schema = json.loads(schema_file.read_text())
    people = pd.read_csv(args.cohort / "participants.csv", dtype={"sample_id": str})
    train = people.loc[people["split"] == "train"]
    sample_ids = set(train.groupby(["has_protein", "has_metabolite"]).head(8)["sample_id"])
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    for assay, filename in (("protein", "proteins.csv.gz"), ("metabolite", "metabolites.csv.gz")):
        names = schema[f"{assay}_features"]
        frame = pd.read_csv(args.cohort / filename, dtype={"eid": str})
        if list(frame.columns) != ["eid", *names]:
            raise ValueError(f"{filename} requires the complete ordered assay template")
        frame.loc[frame["eid"].isin(sample_ids)].to_csv(args.output / filename, index=False)
        vectors = rng.normal(size=(len(names), 16)).astype(np.float32)
        np.save(args.output / f"{assay}_semantics.npy", vectors)
    run = args.output / "run"
    command = [
        sys.executable, Path(__file__).with_name("pretrain.py"),
        "--protein-csv", args.output / "proteins.csv.gz", "--metabolite-csv", args.output / "metabolites.csv.gz",
        "--feature-schema", schema_file, "--protein-semantics", args.output / "protein_semantics.npy",
        "--metabolite-semantics", args.output / "metabolite_semantics.npy", "--device", args.device,
        "--workers", "0", "--hidden-dim", "16", "--attention-heads", "2", "--epochs", "1",
        "--batch-size", "2", "--output", run,
    ]
    environment = os.environ.copy()
    environment.setdefault("OMP_NUM_THREADS", "2")
    environment.setdefault("OPENBLAS_NUM_THREADS", "2")
    subprocess.run(command, env=environment, check=True)
    loss = pd.read_csv(run / "metrics/training_metrics.csv")["val_total"].iloc[-1]
    print(f"Validation loss: {loss:.4f}")
    print(f"Checkpoint: {run / 'checkpoints/model_weights_best.pt'}")


if __name__ == "__main__":
    main()
