# Pretraining

The model learns to reconstruct masked protein and metabolite measurements, predict metabolites from proteins, and align representations across assays and repeat measurements.

## Run a one-epoch simulation

From the repository root, choose one command. The example takes eight training participants from each assay-availability group in the included synthetic cohort. It keeps all 2,923 protein and 249 metabolite columns. A model with a hidden width of 16 and random feature embeddings trains for one epoch from scratch. The disease prediction example uses the full pretrained checkpoint.

```bash
# CPU
python training/simulate_pretrain.py runs/pretrain-cpu --device cpu

# NVIDIA GPU with a CUDA-enabled PyTorch installation
python training/simulate_pretrain.py runs/pretrain-gpu --device cuda
```

The selected weights are in `run/checkpoints/model_weights_best.pt` and the training and validation losses are in `run/metrics/training_metrics.csv` under the chosen directory.

## Train on assay tables

Each CSV starts with an `eid` or `sample_id` column and contains one column per assay feature. Identifiers are unique within each table and can contain letters or leading zeros. The proteomics and metabolomics tables can cover different samples. A repeat metabolomics table uses the same feature names as the baseline metabolomics table. Supply plain CSV or gzip-compressed CSV files, with empty cells for missing measurements.

The feature schema is a JSON object containing the ordered arrays `protein_features` and `metabolite_features`. For each assay, supply a numeric floating-point NumPy array with one embedding row per feature in that order. Both arrays use the same embedding width. The protein clustering step requires at least 11 features.

```bash
python training/pretrain.py \
  --protein-csv data/proteins.csv.gz --metabolite-csv data/metabolites.csv.gz \
  --repeat-csv data/repeat_metabolites.csv.gz --feature-schema data/features.json \
  --protein-semantics data/protein_semantics.npy --metabolite-semantics data/metabolite_semantics.npy \
  --batch-size 32 --device cpu --output runs/model
```

Use `--device cuda` for GPU training. Omit `--repeat-csv` when repeat measurements are unavailable. Training shuffles sorted sample identifiers with a fixed seed and reserves 20% each for validation and testing. It fits normalization on observed training measurements and selects the checkpoint with the lowest validation loss.
