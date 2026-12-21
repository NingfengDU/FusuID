# Scripts of the paper

These scripts compute every result of the paper from the image library: the network inputs, the five-fold
cross-validation, the ablation, the extended mode, the dating, the external image sets, the comparison on the OFM
dataset, the outline module and the tests of what the model uses. They use the `fusuid` package of this repository
for the network, the image preparation, the outline module and the dating, so the tool and the paper share one
implementation.

## Setup

Install the package (`pip install -e .` in the repository root, see the main README) and set the folders:

| Variable | Content |
|---|---|
| `FUSUID_LIBRARY` | the library crops in genus folders, named as in the column `file` of `data/*.csv` (not distributed because of copyright) |
| `FUSUID_OFM` | folder `OFM/` of the OFM dataset (Zhang et al., 2024; https://github.com/xiaoyantxx/MFCF) |
| `FUSUID_TURKEY` | Figs 7-18 of Akbaş and Okuyucu (2022) as `fig7.png` ... `fig18.png` (CC0, Zenodo) |
| `FUSUID_MATRIX_PANELS` | the 24 matrix panels of the outline module, `t01.png` ... `t17.png` and `w01.png` ... `w07.png` (`outline.py`; not distributed) |
| `FUSUID_MATRIX_PATCHES` | fossil-free matrix patches for the narrow-rim test (`matrix_test.py rim`; not distributed) |
| `FUSUID_WORK` | where inputs, models, predictions and results are written (default `work/`) |
| `FUSUID_DINOV2_REPO`, `FUSUID_DINOV2_WEIGHTS` | the pretrained DINOv2 ViT-B/14, as for the tool |

On a laptop, limit the CPU threads (`OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`). One fold trains in about 9 minutes on
an RTX 4060 Laptop GPU (1.8 GB of GPU memory); everything was run with PyTorch 2.10.0 and CUDA 12.6.

## Steps

```
python prepare.py library                 network inputs of the 2514 library images
python prepare.py ofm                     OFM images used for training
python train.py main --fold 1             main result, folds 1-5; --fold all gives the released model
python evaluate.py main                   Section 4.1, Figs 6-8
python dating_eval.py                     Section 4.5, Fig. 10, and the constants of the tool
```

| Result | Training | Scoring |
|---|---|---|
| Number of epochs (Fig. 5b) | `train.py epochs --split split_K --seed K --variant no_white --no-ofm --epochs 20`, K = 1-3 | `evaluate.py epochs` |
| Five-fold cross-validation (Section 4.1, Figs 6-8) | `train.py main --fold K` | `evaluate.py main` |
| Ablation (Table 3, Fig. 7) | `train.py <name> --fold K` with `--variant all_patches`, `no_white`, `cls`, `frozen`, `r50`, or `--no-ofm`, `--no-style`; the run without flips reuses `main` | `evaluate.py ablation` |
| Extended mode (Table 4, Supplementary Table 3, Supplementary Note 3) | `train.py extended --fold K --mode extended` | `evaluate.py extended`; `dating_eval.py extended extended` |
| What the model uses (Section 4.4, Fig. 9a-c) | the fold models of `main` and `all_patches` | `explain.py main`, `explain.py all_patches` |
| Rock matrix and automatic outline (Section 4.4, Fig. 9d, Supplementary Table 2) | the fold models of `main` | `matrix_test.py outline`, `matrix_test.py rim`, `matrix_test.py stats` |
| Outline module (Fig. 4, Supplementary Note 2) | `outline.py train` | `outline.py evaluate` |
| Dating (Section 4.5, Fig. 10) | the fold models of `main` | `dating_eval.py` |
| Occurrences per stage in the Paleobiology Database | | `ranges.py fetch`, `ranges.py count` |
| OFM external test, plates from Turkey (Section 4.6, Supplementary Table 1) | `train.py library_only --fold all --variant no_white --no-ofm`; `train.py main`, `all_patches --variant all_patches`, `no_white --variant no_white`, each with `--fold all` | `external.py crops`, `prepare.py ofm_test`, `prepare.py turkey`, `external.py score RUN SET`, `external.py report` |
| Comparison with Zhang et al. (2024) on OFM (Section 4.6, Supplementary Note 1) | `prepare.py ofm_cv`, `ofm_cv.py run ARM K` (ARM `ofm` or `lib`) | `ofm_cv.py score ARM` |

The duplicate checks between OFM and the library are stored in `data/ofm_duplicate_check.csv`; they decide the OFM
images used for training (779) and for the external test (1574). `external.py duplicates` repeats both checks.

## Evaluation protocol

- **Folds.** The 2136 library images were divided at random, within each genus, into five folds of 427 or 428 images
  (`data/library_main_mode_folds.csv`). Each fold model is trained on the other four folds and the 779 OFM images and
  predicts its own fold once; the 16 epochs were fixed on three separate random splits before the folds were scored,
  and the last epoch is kept. No image of a fold is used to choose anything for that fold.
- **Extended mode.** The 378 images of the 37 additional genera were shuffled within each genus (seed 1) and dealt into
  the same five folds. After the division, the training images of a genus with fewer than 20 were repeated up to 20.
- **Scores.** Accuracy, top-3 accuracy and macro-F1 (mean F1 over the genera present). 95 % intervals are percentiles
  of 2000 bootstrap resamples (seed 0) of plates (cross-validation; column `plate_id`), species (OFM), images (Turkish plates, OFM
  comparison) or beds (dating). Models are compared on the same resamples (paired differences).
- **Dating.** For the images of fold k, T, c, β and η are chosen on the out-of-fold predictions of the other four
  folds: T by the log probability of the true genus, c by the log probability of the horizon averaged over beds, β and
  η on the beds with at least two images. The constants of the tool are chosen the same way on all five folds. The
  baselines are the constant answers that score best on the test horizons, chosen with knowledge of the horizons.
- **External sets.** OFM and the Turkish plates were not used to choose any model or constant. An OFM image is left out
  of the external test if either duplicate check reaches a correlation of 0.75 with a library image, and out of
  training if it reaches 0.70, or 0.60 with a library image of the same genus.

## Reproduction check

The scoring scripts were run on the predictions from which the paper was written and reproduce every number of
Sections 4.1-4.6, Tables 3 and 4 and Supplementary Tables 1-3 exactly, as well as the dating constants of the tool
(T = 0.7, c = 16, β = 0.5, η = 0.05; extended mode T = 0.65) and the PBDB counts of the range tables. `prepare.py`
gives network inputs identical, pixel for pixel, to those used in training. `outline.py evaluate` with the released
outline head reproduces the IoU values of Supplementary Table 2. Training cannot be repeated bit for bit, because the
augmentation runs in parallel threads; fold 1 retrained with `train.py` reached an accuracy of 0.780 against 0.787
(difference −0.007; 95 % interval −0.045 to 0.030).
