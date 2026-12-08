"""Extract joint embeddings and protein-to-metabolite predictions on complete assay panels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .disease import assay_schema, read_assays, read_table, split_rows
from .model import load_pretrained


def select_rows(people, assays, requested, test_rows):
    if requested:
        if len(set(requested)) != len(requested):
            raise ValueError("Each requested sample_id must be unique")
        rows = people.index.get_indexer(requested)
        if (rows < 0).any():
            raise ValueError("A requested sample_id is absent from participants.csv")
        return rows
    has_p, has_m = (mask.any(1).numpy() for _, mask in assays)
    rows = []
    for pattern in (has_p & has_m, has_p & ~has_m, ~has_p & has_m):
        matches = test_rows[pattern[test_rows]]
        if len(matches):
            rows.append(matches[0])
    return np.asarray(rows, dtype=int)


@torch.inference_mode()
def run(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but PyTorch cannot access a CUDA device")
    torch.set_num_threads(args.threads)
    model, _ = load_pretrained(args.weights_dir)
    model.to(args.device).eval()
    sizes = {"protein": model.config.N_PROTEINS, "metabolite": model.config.N_METABOLITES}
    people = read_table(args.cohort / "participants.csv")
    splits = split_rows(people)
    assays, _ = read_assays(args.cohort, people, sizes, train=splits["train"])
    rows = select_rows(people, assays, args.sample_id, splits["test"])
    embeddings = []
    predictions = []
    for row in rows:
        p, pm = [x[row:row + 1].to(device=args.device, dtype=torch.float32) for x in assays[0]]
        m, mm = [x[row:row + 1].to(device=args.device, dtype=torch.float32) for x in assays[1]]
        hp, hm = pm.any(1).float(), mm.any(1).float()
        result = model(p, pm, m, mm, hp, hm)
        paired = torch.cat((result["protein_enriched"] * hp[:, None],
                            result["metabolite_enriched"] * hm[:, None]), dim=1)
        embeddings.append(paired[0].cpu().numpy())
        pred = result["cross_metabolite_pred"].masked_fill(~hp[:, None].bool(), float("nan"))
        predictions.append(pred[0].cpu().numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez_compressed(out, sample_id=np.asarray(people.index[rows], dtype=str),
                            fused_embedding=np.stack(embeddings),
                            protein_to_metabolite=np.stack(predictions),
                            metabolite_coordinates=np.asarray(assay_schema(sizes)["metabolite"]),
                            example_metabolite_indices=np.arange(sizes["metabolite"]))
    print(f"Saved {len(rows)} samples, {2 * model.config.HIDDEN_DIM} embedding coordinates "
          f"and {sizes['metabolite']} metabolite predictions per sample.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New .npz file")
    parser.add_argument("--sample-id", nargs="+", help="Selected sample IDs in output order")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.device == "cpu":
        run(args)
        return
    # Use the full-precision attention path for full assay panels.
    previous = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        with sdpa_kernel(SDPBackend.MATH):
            run(args)
    finally:
        torch.backends.mha.set_fastpath_enabled(previous)


if __name__ == "__main__":
    main()
