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

## Comparison with standard detectors (added 7 December 2026, reported apart)

Two standard detectors trained only on the human boxes of the 40 training pages (`baselines_det.py`): Faster R-CNN
ResNet-50 FPN v2 (torchvision, COCO-pretrained, 24 epochs) and YOLO11x (Ultralytics, COCO-pretrained, 100 epochs).
Both are trained on the 640 px native-resolution tiles of the tile detector (`tiles.py`) and slide over the page at
test time. Their selection (score threshold, overlap IoU, containment) is chosen on the 40 training pages out of fold
(the 4 folds of `detectors_4folds.json`), on the grid and with the F1 of `export_selection_ext.py`; the test pages come
from one model trained on all 40 training pages (`baselines_det.py export4`).

For a like-for-like comparison our detector was also run with one model per component trained on all 40 training
pages ("single model"): the re-scorer `rel_model2.py fold full`, with the test-page inputs of `rel_prep_full.py` (the
large-equipment detector `big_A40` and the first pipe U-Net `pipe_seg_v1A40`, both on all 40 pages; the tile detector
`tile_A` was on all 40 already). The training pages keep their out-of-fold inputs.

Test pages (25): F1 is the macro average over pages; pooled F1 = 2 TP / (2 TP + FP + FN) over all boxes. The training
F1 is the out-of-fold F1 on the 40 training pages that chose the selection. † = chosen or added after the test scores
of the standard detectors were seen (every choice still on the training pages only).

| Predictions | Models on the test pages | Selection chosen on | Training F1 | Test P | Test R | Test F1 | Pooled F1 | FP | FN | Lowest page |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` (soup5) | 1 | fixed (score >= 0.5) | 0.623 | 0.742 | 0.708 | 0.704 | 0.703 | 414 | 585 | 0.292 |
| `finetuned` (task 2) | 1 | fixed (score >= 0.5) | 0.647 | 0.803 | 0.708 | 0.728 | 0.732 | 276 | 589 | 0.261 |
| `yolo11x_coco_oofsel` | 1 | 4 folds | 0.869 | 0.901 | 0.863 | 0.877 | 0.842 | 253 | 298 | 0.330 |
| `yolo11x_coco_oofsel` | 0.877 | 0.845 | 0.631 / 0.674 / 0.648 | 0.789 / 0.634 / 0.686 |
| `fasterrcnn_r50fpn_coco_oofsel` | 1 | 4 folds | 0.870 | 0.912 | 0.855 | 0.879 | 0.840 | 230 | 320 | 0.203 |
| `rescorer` (task 1) | 5 fold models, mean | 5 folds, first grid | 0.789 | 0.943 | 0.809 | 0.861 | 0.872 | 78 | 342 | 0.406 |
| `rescorer_full` | 1 | 5 folds, first grid | 0.789 | 0.935 | 0.807 | 0.852 | 0.868 | 101 | 335 | 0.367 |
| `rescorer_d4` | 1 | 4 folds (as the baselines) | 0.768 | 0.935 | 0.788 | 0.839 | 0.853 | 101 | 379 | 0.367 |
| `rescorer_ft40`: base views from the detector fine-tuned on the human boxes | 1 | 4 folds | 0.783 | 0.958 | 0.748 | 0.816 | 0.821 | 60 | 495 | 0.373 |
| `rescorer_ext` † | 5 fold models, mean | 5 folds, wider grid | 0.832 | 0.905 | 0.863 | 0.878 | 0.882 | 163 | 245 | 0.507 |
| `rescorer_full_ext` † | 1 | 5 folds, wider grid | 0.832 | 0.904 | 0.859 | 0.871 | 0.876 | 166 | 261 | 0.444 |
| `rescorer_fr` †: Faster R-CNN as an 8th candidate view | 5 fold models, mean | 5 folds, wider grid | 0.810 | 0.972 | 0.733 | 0.802 | 0.817 | 29 | 526 | 0.189 |
| `fusion_yolo_fullext` †: YOLO11x + re-scorer boxes >= 0.3 it lacks | 1 + 1 | 4 / 5 folds | **0.892** | 0.900 | 0.892 | 0.891 | 0.854 | 267 | 252 | 0.410 |
| `fusion_frcnn_fullext` †: Faster R-CNN + re-scorer boxes >= 0.2 it lacks | 1 + 1 | 4 / 5 folds | 0.889 | 0.905 | 0.910 | **0.905** | 0.864 | 269 | 219 | 0.426 |
| `fusion_frcnn_d4` †: Faster R-CNN + re-scorer boxes >= 0.8 | 1 + 1 | 4 folds | 0.886 | 0.916 | 0.870 | 0.889 | 0.848 | 232 | 297 | 0.223 |
| `fusion_frcnn_ft40` †: Faster R-CNN + re-scorer boxes >= 0.5 | 1 + 1 | 4 folds | 0.885 | 0.910 | 0.884 | 0.893 | 0.850 | 246 | 280 | 0.222 |
| `fusion_fullext_frcnn` †: re-scorer + Faster R-CNN boxes >= 0.98 | 1 + 1 | 5 / 4 folds | 0.859 | 0.887 | 0.905 | 0.889 | 0.879 | 249 | 186 | 0.630 |
| `fusion_rescorer_frcnn` †: the same with the 5 fold re-scorers | 5 + 1 | 5 / 4 folds | 0.859 | 0.887 | 0.902 | 0.890 | 0.879 | 243 | 190 | 0.615 |
| `fusion_fullext_yolo` †: re-scorer + YOLO11x boxes >= 0.5 | 1 + 1 | 5 / 4 folds | 0.862 | 0.859 | 0.914 | 0.879 | 0.855 | 374 | 170 | 0.623 |
| `fusion_d4_frcnn` †: re-scorer + Faster R-CNN boxes >= 0.7 | 1 + 1 | 4 folds | 0.818 | 0.902 | 0.908 | 0.901 | 0.867 | 270 | 210 | 0.546 |
| `fusion_ft40_frcnn` †: re-scorer + Faster R-CNN boxes >= 0.98 | 1 + 1 | 4 folds | 0.853 | 0.928 | 0.867 | 0.890 | 0.863 | 144 | 316 | 0.354 |
| `rescorer_frs0` †: the re-scorer on the Faster R-CNN candidates (`fr_views.py`, `rel_data_frs`) | 1 | 4 folds | 0.878 | 0.955 | 0.841 | 0.886 | 0.868 | 65 | 362 | 0.326 |
| `rescorer_frs` †: the same with Faster R-CNN box features in the re-scorer (`fr_feats.py`, flag `det`) | 1 | 4 folds | 0.874 | 0.924 | 0.835 | 0.872 | 0.857 | 105 | 364 | 0.320 |
| `fasterrcnn_r50fpn_coco_light_oofsel` †: Faster R-CNN, light-line pages re-predicted on the darkened page | 1 | 4 folds | 0.870 | 0.914 | 0.882 | 0.895 | 0.849 | 238 | 289 | 0.203 |
| `rescorer_full_ext_light` †: `rescorer_full_ext` with the light-line correction (`rescore_light.py`) | 1 | 5 folds, wider grid | 0.832 | 0.904 | 0.882 | 0.889 | 0.887 | 171 | 222 | 0.670 |
| `rescorer_frs0_light` †: `rescorer_frs0` with the light-line correction (`frs_light.py`) | 1 | 4 folds | 0.879 | 0.957 | 0.870 | 0.906 | 0.880 | 65 | 327 | 0.326 |
| `fusion_frs0L_frcnnL` †: the line above + light Faster R-CNN boxes >= 0.02 it lacks (third version) | 1 + 1 | 4 folds | **0.889** | 0.919 | 0.909 | **0.912** | 0.859 | 236 | 258 | 0.217 |
| `fusion_frs0L_fullextL` †: `rescorer_frs0_light` + `rescorer_full_ext_light` boxes >= 0.2 | 1 + 1 | 4 / 5 folds | 0.885 | 0.941 | 0.896 | 0.915 | 0.895 | 107 | 249 | 0.597 |

Files: `test_predictions_<name>.json` and, where a selection was chosen, `oof_predictions_<name>.json`. Fusions
(`fusion.py`): the boxes of the first detector plus the boxes of the second that score at least s and overlap none of
the first's (IoU < 0.3), s chosen on the training pages out of fold.

Findings:
- One model instead of the mean of the fold models costs less than 0.01 of test F1 (0.861 -> 0.852 with the first
  grid, 0.878 -> 0.871 with the wider grid); the selection rule matters more. Chosen on the 4 folds of the baselines,
  the re-scorer's out-of-fold F1 is lower (0.768), its threshold higher (0.15) and its test F1 0.839. Re-run with other
  folds or seeds, the re-scorer moves by about 0.03; the standard detectors are steadier.
- Among single detectors Faster R-CNN and YOLO11x have the highest macro F1 (0.879, 0.877) and training F1 (0.870,
  0.869); the re-scorer has the higher pooled F1 (0.868 / 0.876 against 0.840 / 0.842), fewer false positives (101 /
  166 against 230 / 253) and no collapsed page (lowest 0.367 / 0.444; Faster R-CNN 0.203 and YOLO11x 0.330 on AC
  Power_APR1400).
- Base views fine-tuned on the human boxes (`rescorer_ft40`, `ft_views.py`) raise the training F1 (0.768 -> 0.783) but
  not the test F1 (0.839 -> 0.816): the re-scorer becomes more conservative (recall 0.748).
- The two are complementary: a standard detector plus the re-scorer's boxes it lacks beats the detector alone on the
  training pages and on the test pages. By training F1 the best system is YOLO11x plus the re-scorer's boxes (0.892;
  test 0.891, +0.014 over YOLO11x alone); Faster R-CNN plus the re-scorer's boxes is 0.003 behind on the training
  pages (0.889) and scores 0.905 on the test pages (+0.026). The added boxes are mostly large equipment: recall of
  boxes >= 160 px rises from 0.478 to 0.618.

Downstream, on the test pages: each detector's boxes prune the pipe lines and build the graph (`pipeline.py --test-pages --v2 --light --symbols <file>`, then
`eval/score.py lines` and `eval/score.py graph --xcross --light`; the second-version lines from the one U-Net on all 40 training pages):

| Symbols from | Symbol F1 | Line F1 | Edge P / R / F1 | Pair P / R / F1 |
|---|---|---|---|---|
| `rescorer_v2` (5 fold models, mean) | 0.854 | 0.842 | 0.604 / 0.646 / 0.620 | 0.809 / 0.584 / 0.646 |
| `rescorer_full` (single model) | 0.852 | 0.843 | 0.600 / 0.642 / 0.616 | 0.782 / 0.593 / 0.646 |
| `rescorer_d4` (single model) | 0.839 | 0.842 | 0.584 / 0.624 / 0.599 | 0.782 / 0.559 / 0.621 |
| `rescorer_full_ext` † (single model) | 0.871 | 0.845 | 0.617 / 0.670 / 0.638 | 0.758 / 0.618 / 0.660 |
| `fasterrcnn_r50fpn_coco_oofsel` | 0.878 | 0.842 | 0.638 / 0.678 / 0.654 | 0.816 / 0.633 / 0.690 |
| `fusion_yolo_fullext` † | 0.891 | 0.844 | 0.642 / 0.691 / 0.661 | 0.778 / 0.661 / 0.701 |
| `fusion_frcnn_fullext` † | 0.904 | 0.844 | 0.649 / 0.708 / 0.673 | 0.793 / 0.679 / 0.717 |
| `fusion_frcnn_d4` † | 0.888 | 0.843 | 0.643 / 0.688 / 0.661 | 0.821 / 0.646 / 0.701 |
| `fusion_d4_frcnn` † | 0.901 | 0.844 | 0.648 / 0.706 / 0.671 | 0.776 / 0.671 / 0.706 |
| `fusion_rescorer_frcnn` † | 0.890 | 0.846 | 0.639 / 0.700 / 0.664 | 0.763 / 0.659 / 0.694 |

Why the tile detectors do well: they see the page at native resolution and learn only from consistent human boxes.
Recall on the test pages by the longer side of the reference box (page pixels; number of boxes in brackets):

| Detector | < 40 (101) | 40-80 (942) | 80-160 (568) | >= 160 (157) |
|---|---|---|---|---|
| soup5, whole page (pseudo labels) | 0.554 | 0.700 | 0.803 | 0.076 |
| soup5 fine-tuned, whole page (task 2) | 0.465 | 0.704 | 0.803 | 0.083 |
| Faster R-CNN, tiles | 0.782 | 0.810 | 0.935 | 0.478 |
| YOLO11x, tiles | 0.921 | 0.846 | 0.905 | 0.420 |
| re-scorer, single model (`rescorer_full`) | 0.842 | 0.807 | 0.889 | 0.529 |
| YOLO11x + re-scorer boxes † | 0.941 | 0.865 | 0.921 | 0.529 |
| Faster R-CNN + re-scorer boxes † | 0.851 | 0.869 | 0.963 | 0.618 |

The whole-page detectors see the page scaled to about 1280 / 3300 and were trained on pseudo labels that leave out
large equipment (recall 0.08 for boxes >= 160 px). The same YOLO11x on the same tiles started from soup5 with a small
learning rate for 40 epochs (the tile view of the candidate pool) scores 0.783 on the test pages with its threshold
chosen on the training pages (0.733 out of fold); from COCO for 100 epochs, 0.877 (training epochs and learning rate
differ as well).

## Three seeds of each detector (added 14 December 2026)

Every model trained again with seeds 1 and 2 (`BASE_SEED` in `baselines_det.py`; seed 0 is the run above): the four
fold models and the model on all 40 training pages, the selection chosen again on the training pages out of fold. For
the third-version symbol detector each seed uses the Faster R-CNN models of that seed as its first stage
(`fr_views.py`, `rel_prep_full.py fr` with `BASE_SEED` -> `rel_data_frs_s<seed>`) and the re-scorer is trained with
`REL_SEED` of that seed (tags `v3_frs0_seed1`, `v3_frs0_seed2`; `frs_light.py`, `export_selection_ext.py
frs0_light_seed<seed>`). The three runs are scored separately (no averaging of models). Test pages, pooled F1:

| Detector | Seed 0 | Seed 1 | Seed 2 | Pooled F1, mean +- std | P / R (mean) | Macro F1, mean +- std | Training F1 (out of fold), mean +- std |
|---|---|---|---|---|---|---|---|
| Faster R-CNN (`fasterrcnn_r50fpn_coco[_s<seed>]_oofsel`) | 0.840 | 0.849 | 0.840 | 0.843 +- 0.005 | 0.875 / 0.815 | 0.873 +- 0.005 | 0.868 +- 0.003 |
| YOLO11x (`yolo11x_coco[_s<seed>]_oofsel`) | 0.842 | 0.821 | 0.816 | 0.827 +- 0.014 | 0.833 / 0.820 | 0.873 +- 0.006 | 0.864 +- 0.020 |
| Third version (`rescorer_frs0_light[_seed<seed>]`) | **0.880** | **0.869** | **0.871** | **0.873 +- 0.006** | 0.947 / 0.810 | **0.897 +- 0.008** | **0.877 +- 0.002** |

The weakest seed of the third version (0.869) is above the best seed of Faster R-CNN (0.849); the gain is precision.
Seed 0 of the third version, used in the other tables, is the best of its three runs. Standard deviations with n - 1.

## Ablation of the re-scorer's pipe and text tokens (added 7 December 2026)

The re-scorer of task 1 retrained without its pipe tokens, without its text tokens, or without both (`rel_model2.py`
flags `noline`, `notext`; 5 folds of `rescorer_5folds.json`, `rel_data_pipe`, one seed), each with the selection of
task 1 chosen on its own training pages out of fold (first grid, `export_selection_ext.py <name> <tag> tmin=0.1`):

| Re-scorer | Training F1 (out of fold) | Test P | Test R | Test F1 |
|---|---|---|---|---|
| all tokens (task 1, `rescorer`) | 0.789 | 0.943 | 0.809 | 0.861 |
| without pipe tokens (`rescorer_abl_noline`) | 0.813 | 0.945 | 0.813 | 0.862 |
| without text tokens (`rescorer_abl_notext`) | 0.797 | 0.950 | 0.797 | 0.849 |
| without both (`rescorer_abl_nolt`) | 0.779 | 0.959 | 0.761 | 0.828 |

On the third version (`rescorer_frs0_light`: Faster R-CNN candidates, one model on all 40 training pages, 4 folds for
the selection, light-line correction; added 13 December 2026; tags `v3_frs0_noline`, `v3_frs0_notext`, `v3_frs0_nolt`,
`frs_light.py` with `REL_FLAGS`), test pages, pooled F1 (P / R) and macro F1:

| Re-scorer | Training F1 (out of fold) | Test pooled F1 | Test P / R (pooled) | Test macro F1 |
|---|---|---|---|---|
| all tokens (`rescorer_frs0_light`) | **0.879** | **0.880** | 0.957 / 0.815 | **0.906** |
| without pipe tokens (`rescorer_frs0_noline_light`) | 0.867 | 0.857 | 0.950 / 0.781 | 0.873 |
| without text tokens (`rescorer_frs0_notext_light`) | 0.856 | 0.865 | 0.956 / 0.791 | 0.887 |
| without both (`rescorer_frs0_nolt_light`) | 0.860 | 0.864 | 0.958 / 0.787 | 0.884 |

Here both kinds of tokens help: the full model is best on the training and the test pages (0.012 to 0.023), mostly
through recall; the three reduced settings are within 0.01 of each other.

The crop encoder (18 December 2026; tags `v3_frs0_nopre`, `v3_frs0_cn`; `REL_CNN=cnxt` in `rel_model.py`):

| Re-scorer crop encoder | Training F1 (out of fold) | Test pooled F1 | Test P / R (pooled) | Test macro F1 |
|---|---|---|---|---|
| ResNet18 pretrained on P&ID crops with weak labels (`wpre`, third version) | **0.879** | **0.880** | 0.957 / 0.815 | **0.906** |
| ResNet18, ImageNet weights only | 0.844 | 0.865 | 0.964 / 0.785 | 0.881 |
| ConvNeXt-Tiny, ImageNet weights only | 0.830 | 0.851 | 0.947 / 0.773 | 0.873 |

The weakly supervised pretraining on P&ID crops (`pretrain_cnn.py`, no human label) is worth 0.035 on the training pages
and 0.015 on the test pages; a larger ImageNet encoder does not replace it.

On the re-scorer of task 1 (soup5 candidates): the pipe tokens add nothing measurable once the text tokens are there; the text tokens add about 0.01; the two
together about 0.03 (the context is partly redundant). Retrained with other folds or seeds, the re-scorer moved by up
to about 0.03 in the runs above, so the differences of 0.01 are within that range.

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
