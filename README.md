# MultiomicsLM

MultiomicsLM encodes protein and metabolite measurements, predicts metabolite profiles from protein inputs, and supplies molecular representations for disease prediction. A single assay produces a 512-dimensional representation. The paired representation concatenates both assays into 1,024 coordinates.

The [example dataset](examples/README.md) contains **1,000 simulated participants**. Of these, 300 have both assays, 200 have only proteomics and 500 have only metabolomics. The simulator generated 286 diabetes cases and 310 hypertension cases, including 90 participants with both outcomes. Three linked tables contain all inputs and labels. The split assigns 800 participants to training, 100 to validation and 100 to testing.

## Installation

Use Python 3.11. From a Linux shell:

```bash
git clone https://github.com/Qiu-Shizheng/MultiomicsLM.git
cd MultiomicsLM
python -m venv .venv
source .venv/bin/activate
```

Install PyTorch for the device you plan to use, then install the package.

| Device | Command |
| --- | --- |
| CPU | `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu` |
| NVIDIA GPU with a CUDA 12.4-compatible driver | `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124` |

```bash
python -m pip install .
```

The GPU example uses the first CUDA device visible to PyTorch. Other driver configurations are listed in the [official PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v260).

## Download the pretrained model

```bash
curl -fL -o MultiomicsLM-pretrained-weights.zip https://github.com/Qiu-Shizheng/MultiomicsLM/releases/download/v1.1.0/MultiomicsLM-pretrained-weights.zip
echo '2c717a67b11c00d46345be230bd411a6acbb6ea8563c41ecd1d6af2481c3dd4c  MultiomicsLM-pretrained-weights.zip' | sha256sum -c -
python -m zipfile -e MultiomicsLM-pretrained-weights.zip pretrained
```

The archive contains 53,469,435 learned parameters, the fixed feature vectors and protein groups used by the encoders, and the architecture configuration. The example provides a randomly generated measurement table for each assay, with all 2,923 protein columns and 249 metabolite columns in the order used by the pretrained encoders. The two tables share the synthetic participant identifier `eid`. Each feature is standardized using its observed values in the simulated training split. The example outcomes and performance describe this random cohort.

## Fine-tune and predict

The following commands train separate diabetes and hypertension classifiers and reload them to score the 100 held-out participants. Each classifier fine-tunes the two pretrained cross-modal gates and its own prediction head. To train only the linear head, add `--mode frozen` to the fit command.

**CPU**

```bash
multiomicslm-disease fit --device cpu --weights-dir pretrained --cohort examples/cohort --output disease-cpu
multiomicslm-disease predict --device cpu --weights-dir pretrained --cohort examples/cohort --classifiers disease-cpu/classifiers.pt --split test --output predictions-cpu.csv
```

**NVIDIA GPU**

```bash
multiomicslm-disease fit --device cuda --weights-dir pretrained --cohort examples/cohort --output disease-gpu
multiomicslm-disease predict --device cuda --weights-dir pretrained --cohort examples/cohort --classifiers disease-gpu/classifiers.pt --split test --output predictions-gpu.csv
```

Each output CSV has a sample identifier and one predicted probability per disease. Training also writes the validation-selected classifiers and held-out metrics. The [worked example](examples/disease_prediction.md) includes the test-set ROC and precision–recall curves.

## Molecular inference

```bash
multiomicslm-molecular --device cpu --weights-dir pretrained --cohort examples/cohort --output molecular-cpu.npz
multiomicslm-molecular --device cuda --weights-dir pretrained --cohort examples/cohort --output molecular-gpu.npz
```

The default example selects one test participant from each assay pattern. The output includes their identifiers, the paired embedding, and 249 protein-to-metabolite estimates in model-standardized units. A participant with metabolomics alone receives no protein-based estimates. The 249 output columns follow the metabolite order in the input template. Select specific participants using `--sample-id`.

The [pretraining instructions](training/README.md) describe the model objectives and a small training example on CPU or GPU. The source code is available under the [MIT license](LICENSE).

## Statistical comparisons

The [benchmark examples](benchmarks/README.md) fit probabilistic principal components, Gaussian and ridge models for molecular completion, and logistic regression for the two simulated diseases. They use the same predefined training, validation and test participants.

## Citation

[10.5281/zenodo.24958609](https://doi.org/10.5281/zenodo.24958609)
