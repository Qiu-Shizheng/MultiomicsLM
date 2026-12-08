"""Simulate a two-assay cohort on the pretrained model's feature template."""

import argparse
import csv
import gzip
import io
import json
import math
import random
from contextlib import ExitStack
from pathlib import Path


N = 1000
SEED = 7319
DEFAULT_SCHEMA = Path(__file__).resolve().parents[1] / "src/multiomicslm/feature_schema.json"


def make_design(rng):
    """Assign assay availability, then allocate an 80/10/10 split within each group."""
    ids = [f"SYN-{i:04d}" for i in range(1, N + 1)]
    rng.shuffle(ids)
    design = {}
    for members, protein, metabolite in (
        (ids[:300], 1, 1),
        (ids[300:500], 1, 0),
        (ids[500:], 0, 1),
    ):
        n = len(members)
        groups = ["train"] * (8 * n // 10) + ["validation"] * (n // 10) + ["test"] * (n // 10)
        for sample_id, split in zip(members, groups):
            design[sample_id] = (split, protein, metabolite)
    return design


def make_loadings(rng, count, offset=0):
    """Assign an intercept and three factor loadings to each assay feature."""
    loadings = []
    for j in range(offset, offset + count):
        weights = [rng.uniform(-0.35, 0.35) for _ in range(3)]
        weights[j % 3] += rng.choice((-1, 1)) * rng.uniform(0.8, 1.4)
        loadings.append((rng.uniform(-0.5, 0.5), weights))
    return loadings


def draw_assay(rng, latent, loadings, metabolite):
    cells = []
    for baseline, weights in loadings:
        if rng.random() < 0.025:
            cells.append("")
            continue
        value = baseline + sum(w * x for w, x in zip(weights, latent)) + rng.gauss(0, 0.55)
        if metabolite:
            value = math.exp(0.6 + 0.34 * value)
        cells.append(f"{value:.4f}")
    return cells


def draw_case(rng, log_odds):
    return int(rng.random() < 1 / (1 + math.exp(-log_odds)))


def assay_writer(stack, path, names):
    raw = stack.enter_context(path.open("wb"))
    compressed = stack.enter_context(gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0, compresslevel=6))
    out = stack.enter_context(io.TextIOWrapper(compressed, encoding="utf-8", newline=""))
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["eid", *names])
    return writer


def generate(folder, seed, schema):
    with schema.open(encoding="utf-8") as stream:
        template = json.load(stream)
    proteins = template["protein_features"]
    metabolites = template["metabolite_features"]
    for names, count in ((proteins, 2923), (metabolites, 249)):
        if len(names) != count or len(set(names)) != count or "eid" in names:
            raise ValueError("Feature names must match the complete checkpoint template")

    # Separate random streams keep participants and outcomes stable when simulating
    # extra feature blocks. All features follow the same three-factor distribution.
    design_rng = random.Random(seed)
    assay_rng = random.Random(f"assays:{seed}")
    design = make_design(design_rng)
    p_core = make_loadings(design_rng, 64)
    m_core = make_loadings(design_rng, 32)
    p_extra = make_loadings(assay_rng, len(proteins) - len(p_core), len(p_core))
    m_extra = make_loadings(assay_rng, len(metabolites) - len(m_core), len(m_core))

    folder.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        people_file = stack.enter_context((folder / "participants.csv").open("w", encoding="utf-8", newline=""))
        people = csv.writer(people_file, lineterminator="\n")
        people.writerow(["sample_id", "split", "has_protein", "has_metabolite", "diabetes", "hypertension"])
        protein_table = assay_writer(stack, folder / "proteins.csv.gz", proteins)
        metabolite_table = assay_writer(stack, folder / "metabolites.csv.gz", metabolites)
        for sample_id in sorted(design):
            split, has_protein, has_metabolite = design[sample_id]
            latent = [design_rng.gauss(0, 1) for _ in range(3)]
            glycemic, pressure, shared = latent
            diabetes = draw_case(design_rng, -1.6 + 1.8 * glycemic + 0.6 * shared)
            hypertension = draw_case(design_rng, -1.1 + 1.7 * pressure + 0.5 * shared)
            people.writerow((sample_id, split, has_protein, has_metabolite, diabetes, hypertension))
            if has_protein:
                cells = draw_assay(design_rng, latent, p_core, metabolite=False)
                cells.extend(draw_assay(assay_rng, latent, p_extra, metabolite=False))
                protein_table.writerow([sample_id, *cells])
            if has_metabolite:
                cells = draw_assay(design_rng, latent, m_core, metabolite=True)
                cells.extend(draw_assay(assay_rng, latent, m_extra, metabolite=True))
                metabolite_table.writerow([sample_id, *cells])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="A new directory for the three CSV files")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Random seed (default {SEED})")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA, help="Ordered assay feature names")
    args = parser.parse_args()
    generate(args.output, args.seed, args.schema)


if __name__ == "__main__":
    main()
