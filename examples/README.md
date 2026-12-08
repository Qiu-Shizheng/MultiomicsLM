# Synthetic disease prediction cohort

The cohort contains 1,000 simulated participants with binary diabetes and hypertension outcomes. Of the 286 diabetes cases and 310 hypertension cases, 90 participants have both labels.

| Split | Participants | Proteomics | Metabolomics | Both assays | Diabetes cases | Hypertension cases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 800 | 400 | 640 | 240 | 240 | 242 |
| Validation | 100 | 50 | 80 | 30 | 29 | 31 |
| Test | 100 | 50 | 80 | 30 | 17 | 37 |
| Total | 1,000 | 500 | 800 | 300 | 286 | 310 |

## Data files

- [participants.csv](cohort/participants.csv) contains the synthetic `sample_id`, assay availability, split assignment and binary disease labels for each participant.
- [proteins.csv.gz](cohort/proteins.csv.gz) contains 500 rows. Its first column is `eid`, followed by all 2,923 protein features in pretrained model order. Simulated protein values are signed.
- [metabolites.csv.gz](cohort/metabolites.csv.gz) contains 800 rows. Its first column is `eid`, followed by all 249 metabolite features in pretrained model order. Simulated metabolite values are positive.

In both assay tables, `eid` corresponds to `sample_id` in the participant table (for example, `SYN-0001`). An absent row indicates the entire assay is unavailable. A blank cell indicates a missing individual measurement. Each feature is observed in the training split. The [feature schema](../src/multiomicslm/feature_schema.json) lists the ordered names expected by the checkpoint. Identifiers, assay values and disease labels are synthetic. Measurements use arbitrary units.

## Simulation

Three latent factors generate correlated protein and metabolite measurements with feature-specific loadings and independent noise. An exponential transformation gives metabolites a positive scale. The probability of each disease depends on a disease-specific latent factor and a shared factor. The generator assigns participants to training, validation and testing within each assay pattern and omits individual measurements with probability 0.025.

Run the [generator](generate_cohort.py) from the repository root to recreate the files in a new directory:

```bash
python examples/generate_cohort.py --seed 7319 --output simulated-cohort
```
