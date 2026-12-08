# Disease prediction in a simulated cohort

This example fits separate binary classifiers for diabetes and hypertension. Both use the same 800 participants for training, 100 for choosing the epoch and 100 for evaluation. The assay tables contain simulated measurements over the full pretrained panel. Diabetes and hypertension are simulated binary outcomes.

Install the package and extract the pretrained weights into `pretrained/`. From the repository root, run either pair of commands below. Training writes `classifiers.pt`, `test_predictions.csv` and `metrics.json`. The prediction command reloads the classifiers and returns one probability per participant and disease.

## CPU

```bash
python -m multiomicslm.disease fit --cohort examples/cohort --weights-dir pretrained \
  --device cpu --output disease-cpu
python -m multiomicslm.disease predict --cohort examples/cohort --weights-dir pretrained \
  --classifiers disease-cpu/classifiers.pt --split test --device cpu --output predictions-cpu.csv
```

## NVIDIA GPU

Use a CUDA-enabled PyTorch installation. The GPU commands use the first CUDA device visible to PyTorch.

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -m multiomicslm.disease fit --cohort examples/cohort --weights-dir pretrained \
  --device cuda --output disease-gpu
python -m multiomicslm.disease predict --cohort examples/cohort --weights-dir pretrained \
  --classifiers disease-gpu/classifiers.pt --split test --device cuda --output predictions-gpu.csv
```

## Inputs and fitting

The first column of each assay table is `eid`, which joins to `sample_id` in the participant table. The protein and metabolite tables contain the complete 2,923- and 249-feature panels, respectively. Columns follow the exact names and order in the [model template](../src/multiomicslm/feature_schema.json). Empty cells mark unmeasured values and absent rows mark unmeasured assays. Protein values are standardized directly. Metabolite values are transformed using `log1p` before standardization. The model stores the means and standard deviations fitted to the observed training rows.

The default `--mode gates` fine-tunes the two pretrained cross-modal gates and a separate linear classifier for each outcome. Protein and metabolite encoders stay fixed. For participants with one assay, the classifier uses that assay's representation. To fit a linear classifier with both gates frozen, add `--mode frozen` to the fit command. The saved classifiers work on either device with the same pretrained weights.

The `predict` command can also score new simulated rows without labels. Supply a `participants.csv` file with `sample_id`, assay tables with the complete model headers and omit `--split test` to score all rows. A blank measurement is masked. Rows for an entirely missing assay may be absent from that assay table.

## Held-out example

The CUDA example produced the following results on 100 held-out simulated participants. The curves use those same predictions. The dashed diagonal shows chance discrimination. The dotted lines show the case fraction for each outcome.

| Simulated outcome | Test cases | AUROC | Average precision |
| --- | ---: | ---: | ---: |
| Diabetes | 17 | 0.770 | 0.505 |
| Hypertension | 37 | 0.802 | 0.699 |

![ROC and precision–recall curves for two simulated diseases](disease_performance.png)
