# LSF-Net

LSF-Net is a federated network for diabetic retinopathy (DR) in which every hospital trains only the parts of one shared network for which it has labels. In our study five simulated hospitals hold different kinds of labels: lesion masks, DR grades, vessel masks, and optic disc and cup masks. The trained model gives every hospital, and any hospital that joins later, all four outputs from a single model. A hospital that was not part of training can adapt the grade to its own grading practice with at least 20 graded photographs.

This repository contains the code and one notebook that runs the whole pipeline, from downloading the public datasets to retraining a model and using it on photographs.

LSF-Net is a research prototype that was evaluated retrospectively on public data. It is not a medical device and must not be used for decisions about patients.

## Contents

```
notebooks/LSF-Net.ipynb   the complete pipeline, 15 steps
src/                      model, federated training, evaluation, deployment
scripts/                  data download and cache building
reference/                released per-photograph outputs of the five seeds, used for the checks
figures/                  the figures of the manuscript
docs/gates.md             the decision rules that were written down before the experiments, with their outcomes
data/                     local data folder (only the README and the FIVES file list are tracked)
```

The trained model (five seeds, 561 MB) is archived on Zenodo: [DOI to be added]. It is not stored here because of its size and its license.

## Installation

You need Python 3.12 or later. The experiments in the paper ran on one GPU with 32 GB of memory; a CPU is enough for the smoke test and for evaluating a few photographs.

```
git clone https://github.com/tanoor890/LSF-Net.git
cd LSF-Net
python -m venv .venv
source .venv/bin/activate         (Linux, macOS)
.venv\Scripts\activate            (Windows)
pip install -r requirements.txt
jupyter lab
```

For a GPU, install the PyTorch build that matches your CUDA driver first (see pytorch.org) and then run `pip install -r requirements.txt`.

Everything stays inside the repository folder: datasets in `data/`, ImageNet weights in `weights/`, the model in `outputs/final_model/` and all results in `outputs/`. If you want the data on another drive, make `data/` a link to that folder.

## Running the notebook

Open `notebooks/LSF-Net.ipynb` and run it one cell at a time from the top. Please do not use Run All: the data download is large and retraining takes about 40 minutes. Each cell has a short description above it. A cell whose inputs are missing prints what is missing and does nothing, so the notebook runs on any machine as far as that machine allows.

| Steps | What happens | What you need |
|---|---|---|
| 1-2 | settings, imports, paths | nothing |
| 3 | smoke test on generated images | a CPU, about a minute |
| 4-9 | download of the datasets, cache building, count check, ImageNet weights, evaluation sets | internet access, FIVES placed by hand |
| 10-11 | the released model against the released outputs, and its task values | caches and model file |
| 12 | retraining of seed 42 | caches, ImageNet weights, a CUDA GPU |
| 13-15 | the system on photographs, onboarding a new hospital | model file and deployment card |

A first run on a new machine goes like this.

1. Run steps 1 to 3. Step 3 should print `smoke test passed`.
2. Download FIVES from its original source and place it as described in `data/README.md`. The other five datasets are downloaded by step 4.
3. Run steps 4 to 9. Step 7 compares the cache sizes with those of the study; if one says `DIFFERENT`, check the dataset version before going on.
4. Download the model archive, and put `lsf_final_v1.pt` and `lsf_deploy_v2.json` into `outputs/final_model/`.
5. Run steps 10 and 11. On a GPU every test photograph is evaluated, and the outputs must match `reference/` to within 0.002 in mean value and 0.99 in grade agreement. On a CPU only the first `CPU_PHOTOS` photographs of each set are used, with the looser limits 0.01 and 0.95. The model file is checked against its SHA-256 (`320fdbff22b0bbe997dd91b47ee06b8db134d47d21a1a62d182058e15b8a3063`) before use.
6. Run step 12 to retrain seed 42 (30 federated rounds of 100 local steps). Its grade kappa, lesion Dice, disc and cup Dice and vessel Dice are compared with the released seed 42; the limit for each is twice the standard deviation over the five released seeds, and at least 0.005. An interrupted run continues from the last saved round.
7. Run steps 13 to 15 to use the model.

## Using your own photographs

Set `PHOTO_DIR` in step 1 to a folder of fundus photographs (jpg, png, tif or bmp) before running step 14. Each photograph is cropped to the fundus, padded to a square and resized exactly as the training photographs were. Step 14 writes a report image and a summary file for every photograph to `outputs/reproduce/demo/`.

The DR grade follows the international ICDR scale. If your hospital grades by another rule, run the onboarding step (15) first: set `LOCAL_LABELS_CSV` to a CSV with the columns `path` and `grade` (0 to 4) for at least 20 of your own photographs. The step also lists the photographs that a 20% review quota would hand to a person. The review flag cannot detect errors that come from a different grading rule, so onboarding is needed for such a hospital. Please do not upload patient photographs to a shared notebook service.

## Data availability

All datasets are public and are cited in `data/README.md` with the original article and DOI, the source hospital and the license of each. The DOI of each article leads to the dataset and its terms of use. No dataset, photograph or cache is stored in this repository.

## Not included

- The code that produced each of the 75 gate outcomes in `docs/gates.md`, the baseline methods and the scripts that rebuild the tables and figures of the paper.
- The two fresh test hospitals of the paper (SUSTech-SYSU and Messidor) and MAPLES-DR, which have to be downloaded by hand.
- The model weights (see above).

## License

The code is released under the MIT License (`LICENSE`). The model weights are released under CC BY-NC-SA 4.0 for research use, because one training dataset (DDR) has that license and the encoder was initialized with ImageNet weights.

## Citation

[Reference to be added on publication]
