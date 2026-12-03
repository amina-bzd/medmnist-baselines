# medmnist-baselines

[![CI](https://github.com/amina-bzd/medmnist-baselines/actions/workflows/ci.yml/badge.svg)](https://github.com/amina-bzd/medmnist-baselines/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amina-bzd/medmnist-baselines/blob/main/notebooks/colab.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

This repo trains a ResNet-18 from scratch on **DermaMNIST** (skin lesions) and **PneumoniaMNIST** (chest X-ray). Each run is set up by one YAML file. The results are reported next to the numbers published in the MedMNIST v2 paper.

```bash
medmnist-bench train configs/dermamnist_resnet18.yaml
medmnist-bench report runs --update-readme README.md
```

- **One config per experiment.** Every setting lives in a YAML file. The run folder keeps a copy of the config, so you can always see how a result was made.
- **Same protocol as the paper.** It uses Adam with lr 0.001, batch 128 and 100 epochs. The learning rate is multiplied by 0.1 at epochs 50 and 75. There is no augmentation. The model is chosen by its best validation AUC.
- **Honest comparison.** Test AUC and ACC come from the checkpoint picked on validation. They sit next to the paper's Table 3. If you run several seeds, the table shows mean ± SD.
- **Tested offline.** A synthetic dataset with the same shapes lets the tests and CI run the whole pipeline without downloading anything.

## Results

Test-set AUC and ACC for ResNet-18 at 28×28. The paper numbers come from Table 3 of [MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8).

<!-- results:start -->
| Dataset | Model | Seeds | Test AUC | Test ACC | Paper AUC | Paper ACC | Train time (min) |
|---|---|---|---|---|---|---|---|
| dermamnist | ResNet-18 (28) | – | *not run yet* | *not run yet* | 0.917 | 0.735 | – |
| pneumoniamnist | ResNet-18 (28) | – | *not run yet* | *not run yet* | 0.944 | 0.854 | – |

Run the [Colab notebook](notebooks/colab.ipynb) or the commands below. `medmnist-bench report runs --update-readme README.md` then fills this table and adds the learning-curve figure.
<!-- results:end -->

## Datasets

| | DermaMNIST | PneumoniaMNIST |
|---|---|---|
| Source | HAM10000 dermatoscopic images | Paediatric chest X-rays |
| Task | 7 classes (melanoma, nevi, BCC, …) | Binary: normal vs pneumonia |
| Images | 28×28 RGB | 28×28 greyscale |
| Train / val / test | 7,007 / 1,003 / 2,005 | 4,708 / 524 / 624 |
| Licence | CC BY-NC 4.0 | CC BY 4.0 |

The `medmnist` package downloads both datasets on first use, into `data/` (a few MB each at 28×28). They are never committed.

## Quick start

```bash
git clone https://github.com/amina-bzd/medmnist-baselines.git
cd medmnist-baselines
pip install -e ".[dev]"

# check the whole pipeline in under a minute, without downloading anything
medmnist-bench train configs/dermamnist_resnet18.yaml --synthetic --epochs 2

# real runs (a GPU is strongly recommended)
medmnist-bench train configs/dermamnist_resnet18.yaml
medmnist-bench train configs/pneumoniamnist_resnet18.yaml
medmnist-bench train configs/dermamnist_resnet18.yaml --seed 1   # extra seeds give mean ± SD

medmnist-bench report runs --update-readme README.md
```

No GPU? The [Colab notebook](notebooks/colab.ipynb) runs everything on a free T4. On a laptop CPU, 100 epochs take hours rather than minutes.

### Command options

`medmnist-bench train CONFIG` accepts these overrides on top of the YAML file:

| Option | Meaning |
|---|---|
| `--epochs N` | Change the number of epochs (handy for quick checks) |
| `--seed N` | Random seed; each seed gets its own run folder |
| `--device auto\|cuda\|mps\|cpu` | `auto` picks CUDA, then Apple MPS, then CPU |
| `--out-dir DIR` | Where run folders go (default `runs/`) |
| `--synthetic` | Use small synthetic data with the dataset's shapes |

`medmnist-bench report RUNS_DIR` writes `results/RESULTS.md` and `results/curves.png`. With `--update-readme README.md` it also replaces the block between the `results` markers.

## Config files

```yaml
# configs/dermamnist_resnet18.yaml
dataset: dermamnist      # any 2D MedMNIST dataset with a single-label task
size: 28                 # 28, 64, 128 or 224
model: resnet18          # or resnet50
epochs: 100
batch_size: 128
lr: 0.001
milestones: [50, 75]     # learning rate x gamma at these epochs
gamma: 0.1
augment: false           # flips and small rotations when true
seed: 0
```

Other keys are `as_rgb`, `weight_decay`, `num_workers`, `device`, `data_dir`, `out_dir` and `name`. Defaults are in [`config.py`](src/medmnist_baselines/config.py). A misspelt key is an error, not something silently ignored.

## What a run writes

```
runs/dermamnist_resnet18_28_seed0/
├── config.yaml     # the exact settings used
├── history.csv     # per epoch: train loss, val loss, val AUC, val ACC, learning rate
├── best.pt         # weights from the epoch with the best validation AUC
├── metrics.json    # test AUC/ACC of that checkpoint, best epoch, parameters, device, time
└── curves.png      # loss and validation AUC
```

## Implementation notes

- **Model.** This is torchvision's ResNet-18 with random initialisation. For 28×28 inputs the stem changes the way it does for CIFAR ResNets: a 3×3 stride-1 first convolution and no max-pooling. Otherwise a 28-pixel image would shrink to 1×1 after the stem. At 224 the ImageNet stem stays as it is.
- **Metrics.** AUC for a binary task uses the positive-class probability. For multi-class it is the mean one-vs-rest AUC over classes, as in the MedMNIST evaluator. ACC is the arg-max accuracy.
- **Model selection.** The checkpoint is saved whenever validation AUC improves. The test set is only scored once, at the end, on that checkpoint.
- **Reproducibility.** Python, NumPy and PyTorch are seeded, and cuDNN runs in deterministic mode. On the same hardware, the same seed gives the same numbers. Results can still differ slightly between GPU models.

## Project layout

```
configs/                       one YAML file per experiment
notebooks/colab.ipynb          train both models and build the table on a free GPU
src/medmnist_baselines/
├── config.py                  dataclass + YAML loading with validation
├── data.py                    MedMNIST loaders and the synthetic stand-in
├── model.py                   ResNet-18/50 with the small-image stem
├── metrics.py                 AUC and ACC
├── train.py                   training loop, model selection, run outputs
├── report.py                  results table, paper numbers, README update
└── cli.py                     the medmnist-bench command
tests/                         33 tests, all on synthetic data
```

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check . && ruff format --check .
```

CI runs lint, the tests and a 2-epoch synthetic training on Python 3.10–3.13 with CPU-only PyTorch.

## Related

<!-- Link your skin lesion classification project here, e.g. [skin-lesion-classification](https://github.com/amina-bzd/...) -->
- [medseg-metrics](https://github.com/amina-bzd/medseg-metrics): segmentation metrics (Dice, HD95, ASSD) for medical images.

## References

- Yang J., Shi R., Wei D., et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data 10, 41 (2023). [doi:10.1038/s41597-022-01721-8](https://doi.org/10.1038/s41597-022-01721-8)
- Tschandl P., Rosendahl C., Kittler H. *The HAM10000 dataset.* Scientific Data 5, 180161 (2018).
- Kermany D. S., et al. *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell 172(5), 1122–1131 (2018).

## Licence

The code is under the MIT licence. The datasets keep their own licences (see the table above). DermaMNIST is for non-commercial use only.
