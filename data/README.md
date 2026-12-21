# Data tables

The images themselves are not distributed because the source publications are under copyright. Every image is named
anonymously (`<genus>/<genus>_<number>.png`); its plate is given only as an anonymous identifier (`plate_id`).
These tables are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0).

| File | Rows | Content |
|---|---|---|
| `sources.csv` | 17 | references of the source publications of the library |
| `library_all_crops.csv` | 3,004 | every crop extracted: file, genus, species, section (axial or other), genus queried by the original authors, photograph or drawing, magnification, plate, size and SHA-256 |
| `library_main_mode_folds.csv` | 2,136 | images of the 35 genera of the main mode: genus as used, genus as printed, species, plate, whether the plate shows real rock matrix (`real_matrix`, one publication; left out of the matrix tests), the fold (1–5) of the five-fold cross-validation, SHA-256 |
| `extended_mode_additional_images.csv` | 378 | images of the 37 further genera of the extended mode, with their plate and fold |
| `genera_below_20_images.csv` | 78 | genera with fewer than 20 axial-section images, and whether the extended mode covers them |
| `genus_counts.csv` | 118 | images per genus by section type |
| `ofm_training_images.csv` | 859 | images of the public OFM dataset (Zhang et al., 2024) used for training after the removal of likely reprints of library images (file names as in that dataset): 779 in the main mode (`main_mode` = 1) and 745 in the extended mode (`extended_mode` = 1) |
| `specimen_horizons.csv` | 723 | specimens with a reported bed: an identifier of the bed and its first and last stage (stage codes as in `fusuid/stages.py`) |
| `epoch_splits.csv` | 2,136 | the three random divisions of the library into training, validation and unused images on which the number of epochs was chosen |
| `ofm_duplicate_check.csv` | 1,920 | OFM images of 23 library genera with the two duplicate checks against the library: best correlation after cropping, scaling and shifting (`corr`), best correlation of the original files (`ncc`), and the genus of the most similar library image in each check |
| `ofm_cv_images.csv` | 2,219 | OFM images of the 36 genera with at least three images and their fold in the comparison with Zhang et al. (2024) |
| `ofm_cv_library_excluded.csv` | 2,242 | library images left out of training in that comparison, per test fold, because they resemble a test image |
| `turkey_crops.csv` | 78 | single specimens cut from the plates of Akbaş and Okuyucu (2022): genus, figure, letter and box (pixels of the published figure) |
| `outline_specimens.csv` | 1,963 | specimens used to train (1,722) and to test (241, three publications withheld) the outline module |

The genus range tables used by the tool are in `fusuid/data/`:

- `ranges_main.csv` (35 genera) and `ranges_extended.csv` (72 genera): first and last stage of each genus, the number
  of occurrences in each of the 16 stages counted in the Paleobiology Database (https://paleobiodb.org, accessed
  December 2026), and the publications that support the limits of the range (Table 2 of the paper for the main mode;
  short citations for the extended mode, whose full references are listed in the Supplementary Information).
  Ranges marked "to be checked" rest on the source publications of the images only.
- `dating_main.json` and `dating_extended.json`: the dating parameters *T*, *c*, *β* and *η*.

Stage ranges should be confirmed by a fusulinid specialist before the tables are used for formal dating.

Genus labels follow the captions of the original publications. One name was changed: *Praesumatrina* is an
unjustified emendation of *Presumatrina* (Loeblich and Tappan, 1987). No genera were merged.
