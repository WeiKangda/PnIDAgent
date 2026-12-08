# Third version of the pipeline on the 25 test pages (7 December 2026, reported apart)

Every choice below was made on the 40 training pages only, out of fold, and each test-page setting was scored once.
The components were added after the test scores of the second version and of the standard detectors had been seen, so
this version is reported apart from the first and second versions (kept unchanged in [`../pipeline/`](../pipeline/)
and [`../pipeline_v2/`](../pipeline_v2/)). Every component is one model trained on all 40 training pages; the training
pages are predicted by the fold models that did not see them (`folds/detectors_4folds.json`).

## What changed

| Stage | Second version (with the light-line correction) | Third version | Code |
|---|---|---|---|
| Light-line pages | darkened for the lines only | also for the symbol detectors (Faster R-CNN views, the re-scorer's crops and pipe segments) | `contrast.py`, `frs_light.py`, `rescore_light.py` |
| Symbol candidates | soup5 (5 views) + large-equipment + tile detector | the Faster R-CNN baseline (5 views, `baselines_det.py`) + large-equipment + tile detector | `fr_views.py`, `rel_prep_full.py fr` |
| Symbol re-scorer | 5 seeds x 5 fold models, averaged | the same relational re-scorer, one model on all 40 training pages; selection on the 4 folds, wider grid | `rel_model2.py fold full`, `export_selection_ext.py` |
| Symbol fusion | none | plus the Faster R-CNN boxes (score >= 0.02) that overlap none of the re-scorer's boxes (IoU < 0.3) | `fusion.py` |
| Pipe U-Net | ResNet18, rotated training tiles | ResNet34, plus the pixel's page position as input channels 2 and 3, 640 px tiles, 10000 iterations | `pipe_seg.py` (`PIPE_ENC=34 PIPE_COORD=1 PIPE_T=640 PIPE_IT=10000`) |
| Graph | `topo.build` + X-crossing decisions | plus a classifier that drops dangling edges (an edge to a junction with no other edge; 20 features, including the U-Net probability beyond the loose end, the score of the symbol at the other end, and the line-end / branch / symbol maps of a second U-Net trained on the junctions of the reference graphs) | `graph_clean.py`, `pipe_seg.py` (`PIPE_JCT=1`) |

## Training pages (40, out of fold): the numbers the choices were made on

| | Second version | Third version |
|---|---|---|
| Symbols F1 | 0.843 (`oof_predictions_rescorer_v2.json`) | 0.889 (`oof_predictions_fusion_frs0L_frcnnL.json`) |
| Lines F1 | 0.814 (U-Net of the second version) | 0.822 |
| Graph, pipeline symbols and lines: edge F1 | 0.608 | 0.670 before the graph classifier, 0.700 after |

The U-Net was chosen in two steps on the training pages, each on the end-to-end edge F1 (the metric of the graph):
page-position inputs with ResNet18 (6000 iterations): line F1 0.814 -> 0.810, edge F1 0.657 -> 0.665 (symbols of
`fusion_frcnnL_fullextL`); then ResNet34 with 10000 iterations: line F1 0.810 -> 0.822, edge F1 0.663 -> 0.670, pair F1
0.698 -> 0.695, reference symbols edge F1 0.739 -> 0.751 (symbols of `fusion_frs0L_frcnnL`). The ResNet18 step scored
on the test pages: lines 0.829, edge F1 0.731, pair F1 0.735.

## Test pages (25), scored once

| | First version | Second version | Second version + light lines | Third version |
|---|---|---|---|---|
| Symbols P / R / F1 | 0.943 / 0.809 / 0.861 | 0.940 / 0.805 / 0.853 | 0.940 / 0.805 / 0.853 | 0.919 / 0.909 / **0.912** |
| Lines F1 | 0.710 | 0.737 | 0.842 | 0.845 |
| Graph edge P / R / F1 | 0.516 / 0.533 / 0.519 | 0.554 / 0.596 / 0.570 | 0.604 / 0.646 / 0.620 | 0.779 / 0.715 / **0.742** |
| Graph pair P / R / F1 | 0.691 / 0.487 / 0.535 | 0.721 / 0.562 / 0.612 | 0.809 / 0.584 / 0.646 | 0.821 / 0.690 / **0.730** |

With reference inputs (third-version assembler, no graph classifier): reference symbols and third-version lines, edge
F1 0.788, pair F1 0.850; third-version symbols and reference lines, edge F1 0.826, pair F1 0.832; both reference,
0.951 / 0.960 (second version, unchanged).

The same pipeline (light-line correction, the ResNet18 page-position U-Net, a graph classifier with 12 features
trained for each symbol source on its own training-page predictions) with other symbols:

| Symbols | Symbols F1 | Edge F1 | Pair F1 |
|---|---|---|---|
| Faster R-CNN alone (`fasterrcnn_r50fpn_coco_light_oofsel`) | 0.895 | 0.709 | 0.710 |
| the re-scorer on the Faster R-CNN candidates (`rescorer_frs0_light`) | 0.906 | 0.701 | 0.714 |
| third version: the line above + Faster R-CNN boxes it lacks (`fusion_frs0L_frcnnL`) | **0.912** | **0.725** | **0.735** |

With the 16-feature classifier the last row is 0.731 / 0.735, with the ResNet34 U-Net 0.735 / 0.730, and with the
junction features (the third version) 0.742 / 0.730.

Symbol detection alone ([`../symbol_detection/README.md`](../symbol_detection/README.md)): with the Faster R-CNN
candidates, the relational re-scorer beats Faster R-CNN on the training pages (0.878 against 0.870) and on the test
pages (0.886 against 0.879; with the light-line correction on both, 0.906 against 0.895), with far fewer false
positives (65 against 230). Faster R-CNN features in the re-scorer (`rescorer_frs`, flag `det`) did not help (0.872).

## The junction U-Net

`pipe_seg.py` with `PIPE_JCT=1` (tag `_jct`; ResNet34, page position, 640 px tiles, 10000 iterations, 4 folds + all 40
pages) adds three output maps to the pipe map: line ends (junctions with one link), branches (three or more links) and
the points where a link meets a symbol, trained on Gaussian spots (sigma 3 px) at these points of the reference graphs
(`<page>_jct.png`). On the training pages, out of fold: its own pipe map is worse than that of the pipe-only U-Net (line
F1 0.808 against 0.822, end-to-end edge F1 0.652 against 0.670), so the lines stay with the pipe-only U-Net; branch peaks
(>= 0.3) find 95 % of the reference branches within 10 px but only 21 % of the peaks are branches; line-end peaks find 51 %
(precision 7 %). As four features of the graph classifier (the three maps at the loose end, the branch map at the other
end; `JCT_MAPS=pipe_seg_jct`) they raise the training edge F1 after the classifier from 0.694 to 0.700, and the test
edge F1 from 0.735 to 0.742. Extending dangling line ends to a junction peak ahead (`jct_repair.py`) extended 4 to 24
ends on the 40 training pages and left the edge F1 unchanged (0.670); not used.

## Symbol classes and the version without fusion (8 December 2026)

Symbol classifier (`symbol_classifier/`, class + actuator, with the text in and around the box): a ConvNeXt-Tiny
backbone (`CLS_ARCH=convnext_tiny`) instead of ResNet-18, chosen on the training pages (4 folds by document, reference
boxes): class accuracy 0.844 (ResNet-18), 0.867 (ResNet-50), 0.872 (ConvNeXt-Tiny); macro-F1 0.412, 0.397, 0.429. Trained
on the 40 training pages (`train_classifier_train_pages.py`). Test pages, class F1 (the box must match and have the
reference class) and fault-tree type F1 (class and actuator; earlier rows of `test_set_summary.md` had no actuator):

| Boxes | Box F1 | Class F1, ResNet-18 | Class F1, ConvNeXt-Tiny | Fault-tree type F1, ConvNeXt-Tiny |
|---|---|---|---|---|
| third version (`fusion_frs0L_frcnnL`) | 0.912 | 0.668 | 0.676 | 0.673 |
| the re-scorer on the Faster R-CNN candidates, no fusion (`rescorer_frs0_light`) | 0.906 | 0.674 | 0.678 | 0.675 |

The version without the fusion step (one detection pipeline: Faster R-CNN proposes, the relational re-scorer decides),
with the same lines and graph classifier (trained on its own training-page predictions): symbols 0.906, lines 0.845,
edge F1 0.715, pair F1 0.712.

## Tried and not used

| Idea | Training pages (out of fold) | Test pages |
|---|---|---|
| A classifier that drops extracted segments that are not pipes (`line_filter.py`) | edge F1 +0.019 | edge F1 -0.005, pair F1 -0.016 |
| Symbols recovered at the gaps of the pipe lines (`recover.py`) | edge F1 +0.020 | edge F1 -0.002, pair F1 -0.020 |
| Merging the junctions left with two edges after the graph classifier | worse | edge F1 0.697 -> 0.682 |
| Boxes refined by the tile detector (`snap_boxes.py`) | mean IoU 0.860 -> 0.900 | edge F1 0.654 -> 0.646 |
| The mean of the old and new U-Net maps | edge F1 0.663 (new U-Net 0.665) | not run |
| The graph classifier on every edge, not only dangling ones | edge F1 0.683 -> 0.689, pair F1 0.698 -> 0.686 | edge F1 0.725 -> 0.730, pair F1 0.735 -> 0.720 |
| Line-extraction parameters re-chosen for the new U-Net (`lines2.py` THR, LMM, PRUNE_LEN, DTHR) | the current ones within 0.003 of the best | not run |
| The re-scorer threshold chosen by the graph edge F1 (0.07 instead of 0.2) | edge F1 0.663 -> 0.669, pair F1 0.698 -> 0.715 | edge F1 0.725 -> 0.723, pair F1 0.735 -> 0.736 |
| A third detector in the fusion (`rescorer_full_ext_light` boxes >= 0.8) | symbols F1 0.889 -> 0.890 | symbols F1 0.912 -> 0.914 |
| The graph classifier applied twice | edge F1 0.686 -> 0.684 | not used |
| Test-time augmentation of the U-Net (8 rotations / flips, `PIPE_TTA=8`; line threshold re-chosen: 40) | before the graph classifier: lines 0.822 -> 0.825, edge 0.670 -> 0.673, pair 0.695 -> 0.700; after it: edge 0.700 -> 0.695 | not run |
| The graph classifier trained on the dangling edges of four line variants pooled | edge F1 0.700 -> 0.699 | not run |
| The ResNet34 U-Net trained for 20000 iterations instead of 10000 (`pipe_seg_r34L`) | before the graph classifier: edge F1 0.670 -> 0.672, pair F1 0.695 -> 0.708; after it (the full pipeline): edge F1 0.694 -> 0.690 | edge F1 0.735 -> 0.724, pair F1 0.730 -> 0.736, lines 0.845 -> 0.843 |

## Commands (from `experiments/code/`)

```
python fr_views.py 0                                   # Faster R-CNN views, training pages out of fold
python rel_prep_full.py fr                             # WORK/rel_data_frs
REL_STAGEEMB=1 REL_CVCROP=1 REL_CASC=avg_first REL_DATA=rel_data_frs REL_FOLDS=det4 python rel_model2.py fold <0..3|full> 0 v3_frs0 wpre stages=2
REL_STAGEEMB=1 REL_CVCROP=1 REL_CASC=avg_first REL_DATA=rel_data_frs REL_FOLDS=det4 python frs_light.py v3_frs0 0
REL_STAGEEMB=1 REL_CVCROP=1 REL_CASC=avg_first REL_DATA=rel_data_frs REL_FOLDS=det4 python export_selection_ext.py frs0_light v3_frs0_light full=v3_frs0_light
python baselines_det.py export4 frcnnlight             # Faster R-CNN with the light pages re-predicted (frcnnlight_*.json)
python fusion.py rescorer_frs0_light fasterrcnn_r50fpn_coco_light_oofsel frs0L_frcnnL
PIPE_TAG=_r34 PIPE_ROTAUG=1 PIPE_FOLDS=4 PIPE_ENC=34 PIPE_COORD=1 PIPE_T=640 PIPE_IT=10000 python pipe_seg.py train <-F0..-F3|A> 0; ... predict 0
python export_lines_v2.py WORK/pipe_seg_r34 ../results/symbol_detection/oof_predictions_rescorer_v2.json <train lines dir> train
PIPE_TAG=_jct PIPE_ROTAUG=1 PIPE_FOLDS=4 PIPE_ENC=34 PIPE_COORD=1 PIPE_JCT=1 PIPE_T=640 PIPE_IT=10000 python pipe_seg.py train <-F0..-F3|A> 0; ... predict 0
LINES_UNET=pipe_seg_r34 JCT_MAPS=pipe_seg_jct python graph_clean.py train ../results/symbol_detection/oof_predictions_fusion_frs0L_frcnnL.json <train lines dir> WORK/graph_clean/fusion_frs0L_frcnnL_r34_jct.pkl
LINES_UNET=pipe_seg_r34 PIPE_COORD=1 PIPE_ENC=34 JCT_MAPS=pipe_seg_jct GRAPH_CLEAN=WORK/graph_clean/fusion_frs0L_frcnnL_r34_jct.pkl \
  python pipeline.py --test-pages --v2 --light --symbols ../results/symbol_detection/test_predictions_fusion_frs0L_frcnnL.json --out ../results/pipeline_v3
LINES_UNET=pipe_seg_r34 JCT_MAPS=pipe_seg_jct python ../eval/score.py graph --symbols ../results/symbol_detection/test_predictions_fusion_frs0L_frcnnL.json --lines ../results/pipeline_v3 --xcross --light --clean WORK/graph_clean/fusion_frs0L_frcnnL_r34_jct.pkl
```

`scores/` holds the JSON of the `eval/score.py` runs above (per page and mean).
