# Task 1: the symbol detector retrained on this release

Every component that uses labels of the training pages was retrained on the 40 `A_train` pages of this release
(`labels/` for the symbols, [`../../gt_lines/`](../../gt_lines/) for the pipes), with the folds of
[`../../folds/`](../../folds/). The code is [`../../code/`](../../code/) (paths in `config.json`, see its `README.md`).
Run on 2 x RTX 3090, 29 November 2026.

## Results (scored with `eval/score.py`)

| Predictions | Pages | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| `test_predictions_rescorer.json` | 25 test | 0.943 | 0.809 | **0.861** | 1426 | 78 | 342 |
| `test_predictions_base.json` | 25 test | 0.742 | 0.708 | 0.704 | 1183 | 414 | 585 |
| `oof_predictions_rescorer.json` | 40 training, out of fold | 0.887 | 0.740 | 0.789 | 1312 | 161 | 413 |
| `oof_predictions_base.json` | 40 training | 0.589 | 0.693 | 0.623 | 1234 | 796 | 491 |
| `test_predictions_finetuned.json` (task 2) | 25 test | 0.803 | 0.708 | 0.728 | 1179 | 276 | 589 |
| `oof_predictions_finetuned.json` (task 2) | 40 training, out of fold | 0.648 | 0.684 | 0.647 | 1226 | 647 | 499 |
| `test_predictions_rescorer_v2.json` (second version) | 25 test | 0.940 | 0.805 | 0.853 | 1426 | 86 | 342 |
| `oof_predictions_rescorer_v2.json` (second version) | 40 training, out of fold | 0.866 | 0.831 | 0.842 | 1449 | 200 | 276 |
| base detector, training out of fold + test | all 65 | 0.648 | 0.699 | 0.654 | 2417 | 1210 | 1076 |
| fine-tuned (task 2), training out of fold + test | all 65 | 0.708 | 0.693 | 0.678 | 2405 | 923 | 1088 |
| re-scorer, training out of fold + test | all 65 | 0.909 | 0.767 | **0.816** | 2738 | 239 | 755 |
| re-scorer, second version, training out of fold + test | all 65 | 0.894 | 0.821 | 0.846 | 2875 | 286 | 618 |

Second version: the same re-scorer trained with 5 random seeds and averaged (`export_detection_v2.py`;
`seeds_v2.json` gives the training-page F1 for 1 to 5 seeds: 0.789, 0.836, 0.834, 0.838, 0.842). Out of fold this
averages one model per seed, while the test pages were already the mean of 5 fold models, and on the test pages it does
not improve (0.861 -> 0.853). See [`../pipeline_v2/README.md`](../pipeline_v2/README.md).

On all 65 pages (each training page out of fold, each test page from the test predictions) the re-scorer improves 55
pages and lowers 9 (four Davis-Besse report pages, AFW (Vogtle), AFW_APR1400, Control room HVAC_APR1400, ESW_APR1400,
SWS_(Surry) FSAR). With the earlier labels the same comparison gave 0.678 -> 0.840 (branch `verified-annotations`,
`symbol_detection/README.md`).

For comparison, the published predictions of the earlier labels (`verified_annotations/symbol_detection/results/test_predictions_new_method.json`)
score F1 0.849 (TP 1375, FP 115, FN 393) against this release.

Candidate coverage on the test pages ([`coverage.json`](coverage.json)): a reference box is covered when a candidate has
IoU >= 0.5 with it. Base detector alone 0.831 (macro over pages; 0.812 of all boxes), all 7 views 0.942 (0.934).

The selection of the re-scorer, chosen on the training pages (out of fold) by `rel_model2.py eval`: score >= 0.10, then
a box is dropped if it overlaps a higher-scored kept box with IoU >= 0.3, or if one of the two covers >= 80% of the other.

## Files

| File | Content |
|---|---|
| `test_predictions_rescorer.json` | the 25 test pages: mean of the 5 fold re-scorers, each with its left-right flip |
| `test_predictions_base.json` | the base detector (soup5) alone, score >= 0.50 |
| `oof_predictions_rescorer.json` | the 40 training pages, each from the fold re-scorer that did not see it (`rescorer_5folds.json`) |
| `oof_predictions_base.json` | the base detector on the 40 training pages, score >= 0.50 (it never saw a human label of these pages) |
| `candidates/<page>.json` | the merged candidate pool of every page: `{"views": [7 names], "boxes": [[x0, y0, x1, y1, s1..s7], ...]}`; a view's score is 0 when it did not propose the box |
| `coverage.json` | candidate coverage on the test pages |

The 7 views: the base detector on the page (`base`), scaled by 1.25 and 0.8, flipped left-right and up-down; the
large-equipment detector (`large_equipment`) and the tile detector (`tile`). For a training page the last two come from
the fold model that did not see it (`detectors_4folds.json`); for a test page from the model trained on all 40 pages.

## What was retrained, and what was reused

| Component | Labels | Here |
|---|---|---|
| Base detector soup5, views 1-5 | pseudo labels only, no human label of the 65 pages | not retrained; its predictions are the same as before (the page images are unchanged) |
| Crop encoder pretraining | none (pseudo-labeled datasets) | not retrained (`cnn_weakpre.pt`) |
| Tile detector | human symbol boxes | retrained: 4 folds + all 40 pages (Ultralytics validation on `A_train[::8]`, monitoring only, last epoch used) |
| Large-equipment detector | human symbol boxes (longer side >= 150 px) | retrained: 4 folds + one model on 35 of the 40 pages (the 5 pages `A_train[::8]` are its Ultralytics validation set, which only monitors training: the last epoch is used, no weights are selected on them) |
| Pipe U-Net | human pipe lines | retrained on `gt_lines/` (solid and dashed), 2 folds |
| Relational re-scorer | human symbol boxes and pipe lines | retrained, 5 folds, with the new U-Net's pipe context and the text of task 3 |

Fold rules (all by document: the pages of one document stay in one fold): `detectors_4folds.json` and
`pipe_unet_2folds.json` put the documents, largest first, into the fold with the fewest symbols so far (symbol counts
448 / 441 / 413 / 423 and 887 / 838); `rescorer_5folds.json` assigns the 22 documents to 5 folds at random
(`numpy.random.RandomState(0).permutation`, document i to fold perm[i] mod 5), so its folds differ in size (6, 20, 6,
4, 4 pages; 20 because the 9 pages of the Davis-Besse report are one document). A fold model is trained on the
other folds and predicts its own fold; there is no separate validation fold.

## How much of the gain comes from the human labels

Four detectors, scored on the same pages (F1 at IoU >= 0.5; test = 25 test pages, 65 = training pages out of fold +
test pages):

| Detector | Stages | Human labels | Test P | Test R | Test F1 | 65 pages F1 |
|---|---|---|---|---|---|---|
| base detector soup5 (`*_predictions_base.json`) | one | none | 0.742 | 0.708 | 0.704 | 0.654 |
| soup5 fine-tuned on the training pages (task 2) | one | 40 training pages | 0.803 | 0.708 | 0.728 | 0.678 |
| two-stage, label-free (`*_predictions_nolabel.json`) | two | none | 0.790 | 0.680 | 0.707 | 0.670 |
| two-stage, the re-scorer of task 1 | two | 40 training pages | 0.943 | 0.809 | **0.861** | 0.816 |

The label-free two-stage detector (`rel_prep_nolabel.py`, `export_nolabel.py`, re-scorer tag `v3_nolabel`) is the
re-scorer of task 1 with every human label removed:
- its candidates come from the 5 views of soup5 only, because the tile and large-equipment detectors were trained on
  human boxes;
- its pipe segments are rule-based instead of the U-Net trained on human pipe lines, and the auxiliary pipe labels are
  off;
- it is trained on pseudo labels, the boxes of soup5 with score >= 0.50 on the 40 training pages;
- its selection is fixed in advance (probability >= 0.5, overlap IoU 0.5), since no label can choose it.

The crop encoder (pretrained without labels), the text and the folds are unchanged. It keeps 1,382 of the 1,597 test
boxes of soup5 and adds 30, so it mostly learns to reproduce its pseudo labels. It gains in precision and loses in
recall, about the same F1 as soup5 (0.707 against 0.704 on the test pages; on the training pages out of fold 0.646
against 0.623). With the selection chosen on the human labels of the training pages instead (`*_nolabel_tuned.json`,
for reference only), the test F1 is 0.713.

The gain of the re-scorer (0.704 -> 0.861) therefore comes from the 40 annotated training pages, not from the second
stage alone. Spent on the re-scorer, those pages give +0.157. Spent on fine-tuning the one-stage detector, they give
+0.024.

## Commands

From `experiments/code/` (each training command is listed with its wall time on one RTX 3090):

```
python big_data.py                       # large-equipment data: A pages without A[::8], boxes with longer side >= 150 px
python tiles.py && python folds4.py      # tile data (all A pages and the 4 folds), large-equipment fold data
python train_tile.py A 0                 # 37 min (40 epochs, from soup5)
python train_tile.py F0 0                # 24 min;  F1 28 min, F2 30 min, F3 32 min
python train_big.py 0 A                  # 4 min (150 epochs, YOLO11s);  F0..F3 3 min each
python pipe_seg.py train A1 0            # 6 min;  A2 6 min
bash phase2.sh                           # fold predictions of the detectors, the 7-view pool, pipe maps, re-scorer data (about 3 min)
REL_STAGEEMB=1 REL_CVCROP=1 REL_DATA=rel_data_pipe REL_CASC=avg_first python rel_model2.py fold <k> 0 v3_prt2cv_se wpre stages=2   # k = 0..4, 8 min each
REL_STAGEEMB=1 REL_CVCROP=1 REL_DATA=rel_data_pipe REL_CASC=avg_first python rel_model2.py eval v3_prt2cv_se
python export_detection.py v3_prt2cv_se  # the files of this folder
```

`run_jobs.sh` runs such a list on one GPU and logs the times; `phase2.sh` / `phase2b.sh` are the exact sequence used.

Seeds: Ultralytics training with its default `seed=0, deterministic=True`; the pipe U-Net `random.seed(0)`,
`torch.manual_seed(0)`; re-scorer fold k with seed k (`REL_SEED=0`).

Environment: Python 3.9.25, PyTorch 2.5.1 + CUDA 12.1, Ultralytics 8.4.51, OpenCV 4.13.0, NumPy 2.0.2, NVIDIA driver
580.196.07; PP-OCRv5 through PaddleOCR 3.7.0 / PaddlePaddle 3.2.0 (separate environment).

## Task 2: the base detector fine-tuned on the training pages

`test_predictions_finetuned.json`: soup5 fine-tuned on the 40 training pages (`finetune.py`: the pages scaled by
1280 / 3300 and cut into 1280 px tiles, used 3 times, with 200 replay tiles from each of 4 of soup5's own training sets;
20 epochs, SGD, lr 0.001, seed 0; 33 min), predicted like the base detector (score >= 0.50).
`oof_predictions_finetuned.json`: each training page from the model fine-tuned on the other 3 folds of
`detectors_4folds.json` (31 to 33 min each). Commands: `python finetune.py tiles`, then for k = A, F0..F3
`python finetune.py build <k> <k>`, `python finetune.py train <k> 0`; `python finetune.py predict A 0 B`,
`python finetune.py predict F<k> 0 F<k>`; `python export_finetune.py`.

## Pipe probability maps

`pipe_probability_maps.zip` (release asset): the U-Net pipe probability of every page as an 8-bit PNG of the page size,
non-zero only on ink (gray < 160); training pages from the fold model that did not see them, test pages the mean of the
two. Pipe segments extracted from them (`structure.segments`) score on the test pages P 0.801, R 0.692, F1 0.710 against
`gt_lines/` (`eval/score.py lines`); rule-based extraction without the U-Net scores P 0.310, R 0.750, F1 0.369.
On three test pages drawn with very thin lines (AFW, CCWS and ESW of APR1400) the U-Net marks almost no pipe ink (as did
the model of the earlier labels), which lowers the line and graph scores of the whole pipeline.
