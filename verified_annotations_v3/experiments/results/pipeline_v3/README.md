# Third version of the pipeline on the 25 test pages (7-8 December 2026, reported apart)

Every choice below was made on the 40 training pages only, out of fold, and each test-page setting was scored once.
The components were added after the test scores of the second version and of the standard detectors had been seen, so
this version is reported apart from the first and second versions (kept unchanged in [`../pipeline/`](../pipeline/)
and [`../pipeline_v2/`](../pipeline_v2/)). Every component is one model trained on all 40 training pages, and no
models are averaged or fused; the training pages are predicted by the fold models that did not see them
(`folds/detectors_4folds.json`).

## The pipeline

| Stage | Second version (with the light-line correction) | Third version | Code |
|---|---|---|---|
| Light-line pages | darkened for the lines only | also for the symbol detector (Faster R-CNN views, the re-scorer's crops and pipe segments) | `contrast.py`, `frs_light.py` |
| Symbol candidates | soup5 (5 views) + large-equipment + tile detector | the Faster R-CNN baseline (5 views, `baselines_det.py`) + large-equipment + tile detector | `fr_views.py`, `rel_prep_full.py fr` |
| Symbol re-scorer | 5 seeds x 5 fold models, averaged | the same relational re-scorer, one model on all 40 training pages (`rescorer_frs0_light`); score >= 0.2 for the symbol output (chosen on the 4 folds by the symbol F1), >= 0.02 for the graph (chosen by the graph edge F1 after the graph classifier) | `rel_model2.py fold full`, `export_selection_ext.py` |
| Symbol classes | ResNet-18 classifier, no actuator passed on | ConvNeXt-Tiny classifier, class and actuator | `symbol_classifier/` (`CLS_ARCH`) |
| Pipe U-Net | ResNet18, rotated training tiles | ResNet34, plus the pixel's page position as input channels 2 and 3, 1024 px tiles (batch 4), 12000 iterations | `pipe_seg.py` (`PIPE_ENC=34 PIPE_COORD=1 PIPE_T=1024 PIPE_BS=4 PIPE_IT=12000`) |
| Missing branch lines | none | traced along the ink from branch peaks of the junction U-Net that lie on a segment without a T (branch map >= 0.5, traces >= 20 px) | `branch_trace.py` |
| Graph | `topo.build` + X-crossing decisions | plus a classifier that drops dangling edges (an edge to a junction with no other edge; 20 features, including the U-Net probability beyond the loose end, the score of the symbol at the other end, and the line-end / branch / symbol maps of a second U-Net trained on the junctions of the reference graphs); then the junctions that had exactly two links are merged (A - J - B -> A - B) | `graph_clean.py`, `pipe_seg.py` (`PIPE_JCT=1`) |

## Training pages (40, out of fold): the numbers the choices were made on

| | Second version | Third version |
|---|---|---|
| Symbols F1 | 0.843 (`oof_predictions_rescorer_v2.json`) | 0.879 (`oof_predictions_rescorer_frs0_light.json`) |
| Lines F1 | 0.814 (U-Net of the second version) | 0.822 (before the branch tracing) |
| Graph, pipeline symbols and lines: edge F1 | 0.608 | 0.667 before the graph classifier, 0.697 after (symbols at 0.02); with the branch tracing 0.672 and 0.701; merging the degree-2 junctions 0.714; with the 1024 px U-Net 0.717 (pair F1 0.709 -> 0.722) |

The re-scorer's threshold for the graph (training pages, graph edge F1 after the graph classifier; symbols F1 in
brackets): 0.2: 0.685 (0.879); 0.1: 0.695 (0.877); 0.05: 0.696 (0.862); 0.02: 0.697 (0.833). The U-Net was chosen in two
steps on the end-to-end edge F1: page-position inputs with ResNet18 (line F1 0.814 -> 0.810, edge F1 0.657 -> 0.665),
then ResNet34 with 10000 iterations (line F1 0.810 -> 0.822, edge F1 0.663 -> 0.670), then 1024 px tiles (whole third
version, out of fold: edge F1 0.714 -> 0.717, pair F1 0.709 -> 0.722). The last step lowered the test scores (lines
0.848 -> 0.846, edge F1 0.732 -> 0.724, pair F1 0.733 -> 0.730); it is kept because every choice is made on the training
pages, and the differences are within the run-to-run variation.

## Test pages (25), scored once

| | First version | Second version | Second version + light lines | Third version |
|---|---|---|---|---|
| Symbols P / R / F1 | 0.943 / 0.809 / 0.861 | 0.940 / 0.805 / 0.853 | 0.940 / 0.805 / 0.853 | 0.957 / 0.870 / **0.906** |
| Class F1 / fault-tree type F1 | 0.679 / 0.291 | 0.678 / 0.291 | - | **0.678** / **0.671** |
| Lines F1 | 0.710 | 0.737 | 0.842 | **0.846** |
| Graph edge P / R / F1 | 0.516 / 0.533 / 0.519 | 0.554 / 0.596 / 0.570 | 0.604 / 0.646 / 0.620 | 0.757 / 0.701 / **0.724** |
| Graph pair P / R / F1 | 0.691 / 0.487 / 0.535 | 0.721 / 0.562 / 0.612 | 0.809 / 0.584 / 0.646 | 0.827 / 0.689 / **0.730** |

Class scores re-scored on 8 December 2026 against the reviewed symbol classes (`../../symbol_classes/review_decisions.csv`, 30 field changes on 26 boxes): fault-tree type F1 of the third version 0.675 -> 0.671 (pooled 0.695 -> 0.693), of the first and second versions 0.286 / 0.287 -> 0.291; class F1 unchanged. The classifier was trained before the review (10 of the changed boxes are on training pages).
The fault-tree type of the earlier versions was scored without an actuator (the pipeline did not pass it on). The
graph's symbols (score >= 0.02) score F1 0.916 on the test pages; the symbol output is the one at 0.2, chosen in advance
on the symbol F1. With reference inputs (third-version assembler, no graph classifier): reference symbols and
third-version lines, edge F1 0.774, pair F1 0.854; third-version graph symbols and reference lines, edge F1 0.819, pair
F1 0.824; both reference, 0.951 / 0.960 (second version, unchanged).

Symbol detection alone ([`../symbol_detection/README.md`](../symbol_detection/README.md)): with the Faster R-CNN
candidates, the relational re-scorer beats Faster R-CNN on the training pages (0.878 against 0.870) and on the test
pages (0.886 against 0.879; with the light-line correction on both, 0.906 against 0.895), with far fewer false
positives (65 against 238). Faster R-CNN features in the re-scorer (`rescorer_frs`, flag `det`) did not help (0.872).

## Update of 16 December 2026: ConvNeXt-Tiny pipe U-Net (`results/pipeline_v3_cnxt/`)

The pipe U-Net is chosen on the training pages by the end-to-end edge F1 (the rule used for the earlier U-Net steps).
Candidates, all with the third-version recipe (page position, 1024 px tiles, batch 4, 12000 iterations, rotated tiles,
4 folds + all 40 pages), training pages out of fold, after the graph classifier and the degree-2 merge:

| Pipe U-Net encoder | Lines F1 | Edge F1 | Pair F1 |
|---|---|---|---|
| ResNet34 (third version) | 0.820 | 0.717 | 0.722 |
| ResNet34 + clDice 0.5 | 0.822 | 0.719 | 0.718 |
| ResNet34 + clDice 1.0 | 0.821 | 0.706 | 0.712 |
| ResNet50 (`PIPE_ENC=50`) | 0.809 | 0.709 | 0.705 |
| **ConvNeXt-Tiny (`PIPE_ENC=cnxt`)** | **0.829** | **0.725** | 0.716 |

ConvNeXt-Tiny has the highest edge F1 and is used (the clDice run, also above the ResNet34 one on the edge F1, was at
first set aside because of its lower pair F1; under the rule the choice among all candidates is ConvNeXt-Tiny). The
graph classifier was trained again on its training lines (threshold 0.3 chosen out of fold; `contract`). Test pages,
once:

| | Lines P / R / F1 (pooled) | Edge P / R / F1 (pooled) | Pair P / R / F1 (pooled) | Reference symbols: edge / pair F1 |
|---|---|---|---|---|
| ResNet34 pipe U-Net | 0.847 / 0.868 / 0.846 (0.829) | 0.757 / 0.701 / **0.724** (0.669) | 0.827 / 0.689 / 0.730 (0.614) | 0.774 / 0.854 |
| ConvNeXt-Tiny pipe U-Net | 0.866 / 0.880 / **0.861** (0.839) | 0.740 / 0.701 / 0.716 (0.667) | 0.819 / 0.700 / **0.734** (0.611) | **0.788 / 0.863** |

The lines are better (also with the reference symbols); the end-to-end edge F1 is 0.008 lower and the pair F1 0.004
higher, both within the run-to-run variation. The ablations above were made with the ResNet34 pipe U-Net.

  PIPE_TAG=_cnxtT PIPE_ENC=cnxt PIPE_ROTAUG=1 PIPE_FOLDS=4 PIPE_COORD=1 PIPE_T=1024 PIPE_BS=4 PIPE_IT=12000 python pipe_seg.py train <-F0..-F3|A> 0; ... predict 0
  LINES_UNET=pipe_seg_cnxtT JCT_MAPS=pipe_seg_jct python graph_clean.py train <graph symbols, training> <traced training lines> WORK/graph_clean/rescorer_frs0_light_graph_cnxtT_jct_bt.pkl   (then "contract": True -> ..._c.pkl)
  LINES_UNET=pipe_seg_cnxtT PIPE_COORD=1 PIPE_ENC=cnxt JCT_MAPS=pipe_seg_jct BRANCH_TRACE=pipe_seg_jct GRAPH_CLEAN=..._c.pkl python pipeline.py --test-pages --v2 --light --symbols <graph symbols, test> --out ../results/pipeline_v3_cnxt

## Update of 18 December 2026: ConvNeXt-Tiny junction U-Net (`results/pipeline_v3_jctC/`)

Two more candidates, training pages out of fold with the ConvNeXt pipe U-Net (edge / pair F1 after the graph classifier
and the degree-2 merge; `contract_cv.py`, now in `code/`):

| Change | Training symbols F1 | Edge F1 | Pair F1 | Used |
|---|---|---|---|---|
| none (16 December version) | 0.879 | 0.725 | 0.716 | - |
| junction U-Net with a ConvNeXt-Tiny encoder (`PIPE_TAG=_jctC PIPE_JCT=1 PIPE_ENC=cnxt`, 640 px, 10000 iterations; branch tracing and graph-classifier features from its maps) | 0.879 | **0.730** | **0.721** | yes |
| re-scorer pipe tokens from the ConvNeXt pipe U-Net (`rel_prep_pipe2.py`, `frs_light.py` with `FRS_UNET`; tag `v3_frs0_cx`) | 0.838 | 0.712 | 0.696 | no |

The graph classifier was trained again with the new junction maps (threshold 0.2 chosen out of fold; `contract`). Test
pages, once:

| | Lines P / R / F1 (pooled) | Edge P / R / F1 (pooled) | Pair P / R / F1 (pooled) | Reference symbols: edge / pair F1 |
|---|---|---|---|---|
| ResNet34 pipe and junction U-Nets | 0.847 / 0.868 / 0.846 (0.829) | 0.757 / 0.701 / **0.724** (**0.669**) | 0.827 / 0.689 / 0.730 (**0.614**) | 0.774 / 0.854 |
| ConvNeXt pipe U-Net | 0.866 / 0.880 / 0.861 (0.839) | 0.740 / 0.701 / 0.716 (0.667) | 0.819 / 0.700 / 0.734 (0.611) | 0.788 / 0.863 |
| ConvNeXt pipe and junction U-Nets | 0.867 / 0.881 / **0.862** (**0.840**) | 0.740 / 0.697 / 0.714 (0.668) | 0.826 / 0.702 / **0.736** (**0.614**) | **0.790 / 0.866** |

  PIPE_TAG=_jctC PIPE_JCT=1 PIPE_ENC=cnxt PIPE_ROTAUG=1 PIPE_FOLDS=4 PIPE_COORD=1 PIPE_T=640 PIPE_IT=10000 python pipe_seg.py train <-F0..-F3|A> 0; ... predict 0
  python branch_trace.py pipe_seg_jctC <training lines> <graph symbols, training> <traced training lines> train 0.5 20
  LINES_UNET=pipe_seg_cnxtT JCT_MAPS=pipe_seg_jctC python graph_clean.py train <graph symbols, training> <traced training lines> WORK/graph_clean/rescorer_frs0_light_graph_cnxtT_jctC_bt.pkl   (then "contract": True)
  LINES_UNET=pipe_seg_cnxtT PIPE_COORD=1 PIPE_ENC=cnxt JCT_MAPS=pipe_seg_jctC BRANCH_TRACE=pipe_seg_jctC GRAPH_CLEAN=..._c.pkl python pipeline.py --test-pages --v2 --light --symbols <graph symbols, test> --out ../results/pipeline_v3_jctC

## Update of 19 December 2026: ConvNeXt-Small pipe U-Net (`results/pipeline_v3_cnxs/`)

Training pages out of fold (edge / pair F1 after the graph classifier and the degree-2 merge; lines F1):

| Pipe U-Net | Junction U-Net | Lines F1 | Edge F1 | Pair F1 | Used |
|---|---|---|---|---|---|
| ConvNeXt-Tiny | ConvNeXt-Tiny, 640 px | 0.829 | 0.730 | 0.721 | (18 December) |
| ConvNeXt-Tiny | ConvNeXt-Tiny, 1024 px, 12000 iterations (`_jctCT`) | 0.829 | 0.732 | 0.720 | |
| ConvNeXt-Small (`PIPE_ENC=cnxs`, `_cnxsT`) | ConvNeXt-Tiny, 1024 px | 0.840 | 0.734 | 0.721 | |
| **ConvNeXt-Small** | **ConvNeXt-Tiny, 640 px** | **0.840** | **0.738** | **0.721** | **yes** |

Also tried on 18 December and not used (training pages): the re-scorer with an ImageNet ConvNeXt-Tiny crop encoder
(symbols F1 0.830, edge F1 0.695) and without the weakly supervised P&ID pretraining of its ResNet18 (0.844, 0.696); see
the symbol detection README. The graph classifier was trained again (threshold 0.15 chosen out of fold; `contract`).
Test pages, once:

| | Lines P / R / F1 (pooled) | Edge P / R / F1 (pooled) | Pair P / R / F1 (pooled) | Reference symbols: edge / pair F1 |
|---|---|---|---|---|
| ResNet34 pipe and junction U-Nets (first third version) | 0.847 / 0.868 / 0.846 (0.829) | 0.757 / 0.701 / 0.724 (0.669) | 0.827 / 0.689 / 0.730 (0.614) | 0.774 / 0.854 |
| ConvNeXt-Tiny pipe and junction U-Nets | 0.867 / 0.881 / 0.862 (0.840) | 0.740 / 0.697 / 0.714 (0.668) | 0.826 / 0.702 / 0.736 (0.614) | 0.790 / 0.866 |
| **ConvNeXt-Small pipe, ConvNeXt-Tiny junction U-Net** | 0.878 / 0.879 / **0.866** (**0.844**) | 0.761 / 0.715 / **0.734** (**0.674**) | 0.842 / 0.698 / **0.740** (**0.622**) | **0.799 / 0.868** |

  PIPE_TAG=_cnxsT PIPE_ENC=cnxs PIPE_ROTAUG=1 PIPE_FOLDS=4 PIPE_COORD=1 PIPE_T=1024 PIPE_BS=4 PIPE_IT=12000 python pipe_seg.py train <-F0..-F3|A> 0; ... predict 0
  LINES_UNET=pipe_seg_cnxsT JCT_MAPS=pipe_seg_jctC python graph_clean.py train <graph symbols, training> <traced training lines> WORK/graph_clean/rescorer_frs0_light_graph_cnxsT_jctC_bt.pkl   (then "contract": True)
  LINES_UNET=pipe_seg_cnxsT PIPE_COORD=1 PIPE_ENC=cnxs JCT_MAPS=pipe_seg_jctC BRANCH_TRACE=pipe_seg_jctC GRAPH_CLEAN=..._c.pkl python pipeline.py --test-pages --v2 --light --symbols <graph symbols, test> --out ../results/pipeline_v3_cnxs

## Update of 20 December 2026: ConvNeXt-Small junction U-Net (`results/pipeline_v3_jctS/`), the current best

With the ConvNeXt-Small pipe U-Net, training pages out of fold: junction U-Net ConvNeXt-Tiny 640 px edge / pair F1
0.738 / 0.721, ConvNeXt-Tiny 1024 px 0.734 / 0.721, **ConvNeXt-Small 640 px (`PIPE_TAG=_jctS PIPE_JCT=1 PIPE_ENC=cnxs`)
0.742 / 0.720**, used (graph classifier trained again, threshold 0.15). Test pages, once:

| | Lines P / R / F1 (pooled) | Edge P / R / F1 (pooled) | Pair P / R / F1 (pooled) | Reference symbols: edge / pair F1 |
|---|---|---|---|---|
| ConvNeXt-Small pipe, ConvNeXt-Tiny junction U-Net | 0.878 / 0.879 / **0.866** (**0.844**) | 0.761 / 0.715 / 0.734 (0.674) | 0.842 / 0.698 / 0.740 (0.622) | **0.799 / 0.868** |
| **ConvNeXt-Small pipe and junction U-Nets** | 0.879 / 0.876 / 0.865 (0.843) | 0.762 / 0.718 / **0.735** (**0.676**) | 0.845 / 0.699 / **0.741** (**0.624**) | 0.799 / 0.863 |

  PIPE_TAG=_jctS PIPE_JCT=1 PIPE_ENC=cnxs PIPE_ROTAUG=1 PIPE_FOLDS=4 PIPE_COORD=1 PIPE_T=640 PIPE_IT=10000 python pipe_seg.py train <-F0..-F3|A> 0; ... predict 0
  then as on 19 December with JCT_MAPS=pipe_seg_jctC replaced by pipe_seg_jctS (branch tracing, graph classifier rescorer_frs0_light_graph_cnxsT_jctS_bt.pkl, pipeline --out ../results/pipeline_v3_jctS)

## 19 December 2026: re-scorer with a ResNet50 crop encoder (`results/pipeline_v3_r50/`), not used

The ResNet50 crop encoder pretrained on P&ID crops with weak labels (`pretrain_cnn.py` with `PRE_ARCH=resnet50`,
`PRE_OUT=cnn_weakpre_r50`; re-scorer `REL_CNN=r50 REL_PRE=cnn_weakpre_r50`, tag `v3_frs0_r50`) against the ResNet18 one,
with the ConvNeXt-Small pipe and ConvNeXt-Tiny junction U-Nets; the graph operating point of each chosen on the training
pages by the edge F1 (ResNet50: score 0.05, overlap IoU 0.5, containment 0.8):

| Re-scorer crop encoder | Training symbols F1 | Training edge / pair F1 | Test symbols pooled / macro F1 | Test class F1 | Test lines F1 | Test edge F1 (pooled) | Test pair F1 (pooled) |
|---|---|---|---|---|---|---|---|
| ResNet18 (current) | 0.879 | **0.738** / 0.721 | **0.880 / 0.906** | **0.678** | **0.866** | **0.734** (0.674) | **0.740** (0.622) |
| ResNet50 | **0.895** | 0.731 / **0.728** | 0.876 / 0.895 | 0.672 | 0.865 | 0.715 (0.656) | 0.718 (0.608) |

On the training pages the ResNet50 re-scorer is better on the symbols and the pair F1 and worse on the edge F1; on the
test pages it is worse on every score. The ResNet18 re-scorer is kept. This decision was made by the authors after the
test scores were seen (the re-scorer had been chosen by the symbol F1, the graph parts by the edge F1, and on the training
pages the two graph scores disagree); it is reported here for that reason. `classify_preds.py` (new) adds the classes of the classifier to a symbol
prediction file; it reproduces the third-version class F1 (0.678).

## Pooled scores

Next to the macro average over the 25 test pages (each page counts once), the pooled score sums TP, FP and FN over all
pages and computes one F1 (large pages count more). `eval/score.py` now writes both (edge counts added on 8 December
2026; the macro values are unchanged). Text: read rate over all reference lines.

| Task | First version pooled / macro | Second version pooled / macro | Third version pooled / macro |
|---|---|---|---|
| Symbols F1 | 0.872 / 0.861 | 0.870 / 0.853 | **0.880 / 0.906** |
| Class F1 | 0.704 / 0.679 | 0.702 / 0.678 | 0.677 / 0.678 |
| Fault-tree type F1 | 0.320 / 0.291 | 0.318 / 0.291 | **0.693 / 0.671** |
| Lines F1 | 0.693 / 0.710 | 0.747 / 0.737 | **0.829 / 0.846** |
| Graph edge F1 | 0.496 / 0.519 | 0.542 / 0.570 | **0.669 / 0.724** |
| Graph pair F1 | 0.461 / 0.535 | 0.520 / 0.612 | **0.614 / 0.730** |
| Text read rate | 0.856 / 0.873 | 0.856 / 0.873 | 0.856 / 0.873 |

| Symbols / lines | Edge F1 pooled / macro | Pair F1 pooled / macro |
|---|---|---|
| Faster R-CNN (light) in the same pipeline (ResNet18 page-position U-Net, 12-feature graph classifier) | 0.647 / 0.709 | 0.594 / 0.710 |
| Third version | **0.669 / 0.724** | **0.614 / 0.730** |
| Reference symbols, third-version lines | 0.730 / 0.774 | 0.775 / 0.854 |
| Third-version graph symbols, reference lines | 0.757 / 0.819 | 0.761 / 0.824 |
| Both reference | 0.914 / 0.951 | 0.932 / 0.960 |

Symbol detection, pooled / macro F1: soup5 0.703 / 0.704, soup5 fine-tuned 0.732 / 0.728, YOLO11x 0.842 / 0.877,
Faster R-CNN 0.840 / 0.879, Faster R-CNN with the light-line correction 0.849 / 0.895, third version 0.880 / 0.906.
The pooled graph scores are lower than the macro ones because the pages with the most reference pairs are among the
hardest (CCWS_APR1400 717 pairs, pair F1 0.475; RCS-POSRV 453, 0.273; AC Power 315, 0.068; SWS 251, 0.342: 43 % of
the 4,004 pairs; median page 99 pairs). VLM baseline B3 (reference symbols marked on the page), best model
InternVL3.5-8B: pair F1 pooled 0.184, macro 0.262; the third-version assembler on the reference symbols: 0.775 / 0.854.

## Where the symbol-pair errors come from (training pages, out of fold; 14 December 2026)

Of the 3,233 reference symbol pairs of the training pages, the third version finds 2,328. Missed pairs: 454 have a symbol
that was not detected; 252 have both symbols but no path between them (only 10 of these could be closed by a straight
inked link from a loose line end; the rest lack a whole piece of line); 199 are joined only through another symbol (175
of them through real symbols, mostly valves: a parallel or bypass line is missing). Extra pairs (582): 369 have a false
symbol; 141 skip a reference symbol in between (76 not detected, 65 detected but bypassed); 72 join symbols that the
reference does not connect. About 55 % of the pair errors come from the symbols.

## Ablation of the third version (test pages)

One step left out at test time, everything else (including the graph classifier) unchanged; scored like the third
version (`eval/score.py graph --xcross --light`). Macro / pooled F1.

| Setting | Lines F1 | Edge F1 | Pair F1 |
|---|---|---|---|
| Third version | 0.846 / 0.829 | **0.724 / 0.669** | **0.730 / 0.614** |
| Without merging the degree-2 junctions (`..._bt.pkl`, no `contract`) | 0.846 / 0.829 | 0.720 / 0.667 | 0.730 / 0.614 |
| Without the graph classifier (and the merge) | 0.846 / 0.829 | 0.687 / 0.631 | 0.730 / 0.614 |
| Without the branch tracing (`pipeline.py` with `BRANCH_TRACE` unset) | 0.843 / 0.824 | 0.728 / 0.672 | 0.731 / 0.617 |
| Without the X-crossing decisions (`topo.build` dot test) | 0.846 / 0.829 | 0.706 / 0.657 | 0.703 / 0.596 |
| Graph symbols at 0.2 instead of 0.02 (`test_predictions_rescorer_frs0_light.json`) | 0.846 / 0.829 | 0.706 / 0.651 | 0.716 / 0.595 |

Symbols, pooled / macro F1: third version 0.880 / 0.906; without the re-scorer (Faster R-CNN with the light-line
correction alone) 0.849 / 0.895; without the light-line correction (`rescorer_frs0`) 0.868 / 0.886. Pipe and text
tokens, on the re-scorer of task 1 (pooled / macro): all 0.872 / 0.861, without pipes 0.878 / 0.862, without text
0.868 / 0.849, without both 0.847 / 0.828. Branch tracing re-applied to the lines without it (`branch_trace.py`, 142
segments added) gives lines F1 0.846 again.

## Variants reported apart

| Variant | Symbols F1 | Lines F1 | Edge F1 | Pair F1 |
|---|---|---|---|---|
| Fusion: the third-version symbols plus the Faster R-CNN boxes (>= 0.02) that overlap none of them (`fusion_frs0L_frcnnL`; two detectors combined, so not the third version) | 0.912 | 0.845 | 0.742 | 0.730 |
| Faster R-CNN alone in the same pipeline (light-line correction, ResNet18 page-position U-Net, 12-feature graph classifier) | 0.895 | 0.829 | 0.709 | 0.710 |
| The third version with the symbols at 0.2 for the graph too | 0.906 | 0.845 | 0.715 | 0.712 |

Symbol classifier: ConvNeXt-Tiny chosen on the training pages (4 folds by document, reference boxes): class accuracy
0.844 (ResNet-18), 0.867 (ResNet-50), 0.872 (ConvNeXt-Tiny). On the test pages it raises the class F1 of the
third-version boxes from 0.674 to 0.678 (fusion boxes: 0.668 -> 0.676).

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
| The re-scorer trained for 100 epochs instead of 60 (`v3_frs0e100`) | symbols F1 0.879 -> 0.868 | not used |
| Branch junctions moved to the nearest branch peak of the junction U-Net (10 to 45 px) | edge F1 0.667 -> 0.664 to 0.667 | not run |
| Before the branch tracing (third version without it) | - | lines 0.845, edge F1 0.730, pair F1 0.729 |
| Before merging the degree-2 junctions | - | edge F1 0.730, pair F1 0.733 |
| The 640 px U-Net (`pipe_seg_r34`) instead of the 1024 px one, everything else the same | edge F1 0.714, pair F1 0.709 | lines 0.848, edge F1 0.732, pair F1 0.733 |
| Merging every junction left with two links after the classifier (also those a dropped edge leaves behind) | edge F1 0.701 -> 0.694 | not run |
| The re-scorer's candidate boxes instead of its refined boxes | symbols F1 0.876 -> 0.875, mean IoU of the matches 0.920 -> 0.931 | not run |
| A classifier of the degree-3 junctions (90 of 724 without a reference junction within 20 px; out-of-fold AUC 0.82); the branch of a rejected T dropped and the junction merged | edge F1 0.714 -> 0.707 to 0.687 | not run |
| A classifier of every edge after the third version (path ink, lengths, degrees, symbol scores, the dangling-edge features), edges below 0.2 dropped | edge F1 0.714 -> 0.715, pair F1 0.709 -> 0.715 | edge F1 0.732 -> 0.734, pair F1 0.733 -> 0.709; not used |
| X crossings: also connected when the branch map of the junction U-Net reaches 0.6-0.7 at the crossing and the ink covers >= 0.8 of the 9 x 9 window there (`xcross.py`, `XC_JCT`; on the labelled crossings of the training pages 66 of 75 right against 62 for the dot test alone) | edge F1 after the graph classifier 0.701 -> 0.699 | not run |
| Re-scorer loss weighting the candidates that touch a reference pipe line by 2 or 4 (`REL_PIPEW` 1, 3) | symbols F1 0.879 -> 0.827 / 0.825; edge F1 after the graph classifier 0.701 -> 0.688 / 0.684 | not run |
| Averaging several seeds or models (re-scorer, classifier) | stopped: no ensembles | - |
| Test-time augmentation of the U-Net (8 rotations / flips, `PIPE_TTA=8`; line threshold re-chosen: 40) | before the graph classifier: lines 0.822 -> 0.825, edge 0.670 -> 0.673, pair 0.695 -> 0.700; after it: edge 0.700 -> 0.695 | not run |
| The graph classifier trained on the dangling edges of four line variants pooled | edge F1 0.700 -> 0.699 | not run |
| The ResNet34 U-Net trained for 20000 iterations instead of 10000 (`pipe_seg_r34L`) | before the graph classifier: edge F1 0.670 -> 0.672, pair F1 0.695 -> 0.708; after it (the full pipeline): edge F1 0.694 -> 0.690 | edge F1 0.735 -> 0.724, pair F1 0.730 -> 0.736, lines 0.845 -> 0.843 |
| The pipe U-Net pretrained on the external PID2Graph pages (762 pages: the 12 real OPEN100 pages, Dataset PID 500 and PID2Graph Synthetic 250, their solid links drawn as pipe targets by `ext_pipes.py`; `pipe_seg.py train ext`, 10000 iterations), then fine-tuned on the training pages as `pipe_seg_r34` (640 px tiles, 10000 iterations; `PIPE_INIT`) | lines 0.822 -> 0.803; edge F1 after the graph classifier and the degree-2 merge 0.714 -> 0.697, pair F1 0.709 -> 0.712 (third version, 1024 px U-Net: 0.717 / 0.722); not used | not run |
| The pipe U-Net trained with the clDice loss added (soft skeletons, `PIPE_CLDICE` 0.5 / 1.0; otherwise the third-version recipe) | lines 0.820 -> 0.822 / 0.821; edge F1 after the graph classifier and the degree-2 merge 0.717 -> 0.719 / 0.706, pair F1 0.722 -> 0.718 / 0.712; below ConvNeXt-Tiny (see the update of 16 December) | not run |
| Symbol recall for the graph (16 December 2026). Training pages, out of fold: the graph symbols (score >= 0.02) find 1,498 of 1,610 reference symbols (93 %); of the 112 lost, 53 are scored high (median 0.99, refined box IoU 0.95) but removed by the duplicate removal next to an overlapping real symbol (Davis-Besse valves, HVAC dampers), 39 score below 0.02, 15 have no candidate with IoU >= 0.5, 5 no candidate at all. Re-chosen selection for the graph (score 0.02 / 0.05, overlap IoU 0.3 / 0.4 / 0.5 / 0.7, containment 0.8 / none; adding back boxes scored >= 0.6 to 0.98 that the duplicate removal dropped) | best edge / pair F1 0.726 / 0.715 against 0.725 / 0.716 (score 0.02, IoU 0.3, containment 0.8); kept | not run; on the test pages 258 of the 1,768 reference symbols are missed, 121 of them on AC Power (an electrical one-line drawing, a kind no training page has) |
| Tried on 20 December 2026 with the ConvNeXt-Small pipe and junction U-Nets (training pages, out of fold; current symbols F1 0.879, edge / pair F1 0.742 / 0.720; a re-scorer change counted only if both the symbols F1 and the edge F1 rise): re-scorer with a P&ID-pretrained ResNet34 crop encoder (`REL_CNN=r34`; symbols 0.875, best edge F1 over the graph selections 0.738); re-scorer with 6 Transformer layers (`REL_L=6`; 0.849, 0.725); branch tracing re-tuned (TAU 0.3 / 0.5 / 0.7, MINLEN 20 / 40; the current 0.5 / 20 stays best); the junction-map crossing rule (`XC_JCT`, XC_TAU 0.5 to 0.8; edge F1 at most 0.737) | not used | not run |

## Candidate sources of the re-scorer and a learned step 9 (added 20 December 2026)

The third-version re-scorer takes its candidates from three detectors: the five views of Faster R-CNN, the large-equipment
YOLO11s and the tile YOLO11x; their boxes are pooled and the re-scorer scores the pooled candidates with the seven view
scores. Strictly this is a stacked ensemble at the candidate level, while the standard detectors compared are single
detectors. Two single-detector versions were trained with the same recipe (4 fold models + 1 on all 40 training pages,
light-line re-prediction, the selection and the graph operating point chosen on the training pages out of fold, the graph
classifier trained on its own training symbols, the current ConvNeXt-Small pipe and junction U-Nets):
`REL_ONLY=1 REL_NVIEW=5` in `rel_prep_full.py` / `frs_light.py`, `VIEW_DET=yolo` in `fr_views.py` / `frs_light.py` for the
five views of the YOLO11x baseline (COCO, 40 training pages, the same 4 folds). Symbols: pooled / macro F1.

| Candidates | Training symbols | Training edge / pair F1 | Test symbols | Test edge F1 (macro / pooled) | Test pair F1 (macro / pooled) | Test lines | Test class / fault-tree type F1 (macro / pooled) |
|---|---|---|---|---|---|---|---|
| Three detectors (current, `rescorer_frs0_light`) | 0.910 / 0.879 | 0.742 / 0.720 | 0.880 / 0.906 | 0.735 / 0.676 | 0.741 / 0.624 | 0.865 | 0.678 / 0.677, 0.671 / 0.693 |
| Faster R-CNN only (`rescorer_frsF_light`, `pipeline_v3_frsF`) | 0.880 / 0.857 | 0.701 / 0.669 | 0.872 / 0.895 | 0.748 / 0.686 | 0.755 / 0.626 | 0.867 | 0.673 / 0.675, 0.668 / 0.694 |
| YOLO11x only (`rescorer_yvsF_light`, `pipeline_v3_yvsF`) | **0.924 / 0.905** | **0.754 / 0.753** | **0.887 / 0.909** | 0.720 / 0.654 | 0.738 / 0.598 | 0.867 | **0.689 / 0.698, 0.681 / 0.713** |

On the training pages the YOLO11x-only version is better in both the symbols F1 and the edge F1 (the rule for a re-scorer
change), and it uses one detector. On the test pages its symbols are better and its edge F1 lower. The Faster R-CNN-only
version is lower on the training pages. Its first stage alone: YOLO11x 0.842 pooled on the test pages, so the re-scorer
adds 0.045 (Faster R-CNN 0.840 -> 0.872 with the Faster R-CNN-only re-scorer).

**Adopted on 20 December 2026** (the training-page rule; decided with the author): the official third version now uses
the YOLO11x-only candidates (`rescorer_yvsF_light`, test pipeline `../pipeline_v3_yvsF/`; symbol output at score 0.02,
duplicate IoU 0.3, containment 0.6; graph symbols 0.02 / 0.3 / 0.8; graph classifier threshold 0.3), so every component
is a single model. Test pages: symbols pooled 0.887 (P 0.897, R 0.877), macro 0.909; lines 0.867 (pooled 0.846);
edge F1 0.720 (pooled 0.654); pair F1 0.738 (pooled 0.598); class F1 0.689 / 0.698, fault-tree type 0.681 / 0.713.
Reference symbols with its lines: edge 0.800, pair 0.866; its graph symbols with reference lines (no graph classifier):
edge 0.791, pair 0.819. Training pages: symbols 0.905 (macro), lines 0.842, edge / pair 0.754 / 0.753.

Three seeds (seed s: the YOLO11x baseline models of seed s give the views, `REL_SEED=s`; tags `v3_yvsF_seed1/2`,
`rescorer_yvsF_light_seed<s>`): test pooled 0.887 / 0.868 / 0.890, **0.882 +- 0.012** (macro 0.906 +- 0.004; training
macro 0.888 +- 0.016), against Faster R-CNN 0.843 +- 0.005 and YOLO11x 0.827 +- 0.014.

Ablations of the official version (each retrained, its selection chosen on the training pages out of fold):

| Setting | Test pooled F1 | P | R | Training F1 (macro) |
|---|---|---|---|---|
| Full (`rescorer_yvsF_light`) | 0.887 | 0.897 | 0.877 | **0.905** |
| First stage alone: YOLO11x with the light-line correction (`yolo11x_coco_light_oofsel`, `light_baseline.py`) | 0.841 | 0.849 | 0.833 | 0.868 |
| Without the light-line correction (`rescorer_yvsF`) | 0.881 | 0.890 | 0.873 | 0.904 |
| Without pipe tokens (`rescorer_yvsFnoline_light`) | 0.878 | 0.965 | 0.805 | 0.882 |
| Without text tokens (`rescorer_yvsFnotext_light`) | 0.867 | 0.895 | 0.841 | 0.891 |
| Without both (`rescorer_yvsFnolt_light`) | 0.865 | 0.908 | 0.826 | 0.886 |
| Crop encoder without the P&ID pretraining (`rescorer_yvsFnopre_light`) | 0.858 | 0.908 | 0.814 | 0.879 |
| ConvNeXt-Tiny crop encoder, ImageNet only (`rescorer_yvsFcn_light`) | 0.888 | 0.932 | 0.848 | 0.897 |

The ConvNeXt-Tiny encoder equals the full model on the test pages but is lower on the training pages, so the ResNet18
with the P&ID pretraining stays. The connectivity ablations, the pair-error breakdown and the recall study above were
made on earlier third-version components and were not repeated.

**Graph parameters re-tuned on the training pages (20 December 2026, adopted).** Greedy search out of fold
(`contract_cv.py` edge F1, ties by pair F1, about 140 settings; the training scores carry the selection): graph symbols
score >= 0.01, duplicate IoU 0.2, no containment removal (was 0.02 / 0.3 / 0.8); `topo.build` snapping `tol=10, pad=10`
(was 12 / 8; `TOPO_KW` in `graph_clean.py`, `pipeline.py`, `eval/score.py`); branch tracing unchanged (0.5 / 20;
`BT_TAU` / `BT_MINLEN` in `pipeline.py`); graph classifier threshold 0.3 with the degree-2 merge (`CV_THRS` in
`contract_cv.py`). Training edge / pair F1 0.754 / 0.753 -> 0.762 / 0.759. Test pages once (`../pipeline_v3_yvsF2/`,
`rescorer_yvsF_light_graph2`): edge F1 0.720 -> **0.725** (P 0.766, R 0.693; pooled 0.654 -> 0.663), pair F1 0.738 ->
0.733 (pooled 0.598 -> 0.597), lines 0.867 (pooled 0.846). Reference symbols with these lines: edge 0.809, pair 0.870;
these graph symbols with reference lines (no graph classifier): edge 0.790, pair 0.806.

**Seven views and line thresholds (21 December 2026, adopted).** On the test pages, 48 of the 157 symbols of at least 160
px had no candidate (640 px tiles cut large equipment; the training pages miss only 9 of 198). Two more down-scaled views
of the same YOLO11x model (0.5x and 0.33x; `VIEW_EXTRA=0.5,0.33` in `fr_views.py`, `rel_prep_full.py`, `frs_light.py`;
`rel_data_yvsFX`, `REL_NVIEW=7`, tag `v3_yvsX`) and the line thresholds of `lines2.py` re-chosen for the ConvNeXt-Small
pipe U-Net on the training pages (`LINES_THR` 20 -> 40, `LINES_DTHR` 64 -> 48; greedy over THR, DTHR, PRUNE_LEN, PRUNE_D,
LMM); graph symbols 0.01 / 0.2 / 0.8, graph classifier threshold 0.25 (chosen together on the training pages).
Training: symbols 0.905 -> 0.919 (macro), lines 0.851, edge / pair 0.762 / 0.759 -> 0.769 / 0.750.
Test pages (`rescorer_yvsX_light`, `../pipeline_v3_yvsX2/`): symbols pooled **0.909** (P 0.941, R 0.880; macro 0.924);
class F1 0.710 / 0.720, fault-tree type 0.695 / 0.729; lines 0.871 (pooled 0.847); edge F1 **0.741** (P 0.788, R 0.705;
pooled 0.689); pair F1 **0.753** (P 0.852, R 0.706; pooled 0.632). Reference symbols with these lines: edge 0.808, pair
0.866; these graph symbols with reference lines (no graph classifier): edge 0.814, pair 0.835.

Three seeds (`v3_yvsX_seed1/2`, the YOLO11x baseline models of that seed; connectivity with the settings of seed 0,
`../pipeline_v3_yvsX2_seed<s>/`): symbols pooled 0.909 / 0.858 / 0.884, **0.884 +- 0.026** (macro 0.905 +- 0.017;
training macro 0.902 +- 0.015); edge F1 0.741 / 0.732 / 0.744, **0.739 +- 0.006**; pair F1 0.753 / 0.730 / 0.739,
**0.741 +- 0.012**; lines 0.870 +- 0.001. Seed 0 is the best of the three for the symbols: the mean on the test pages
rose only from 0.882 to 0.884 (training 0.888 -> 0.902); the connectivity gain holds over the seeds.

Ablations of this version (seed 0; seeds differ by about 0.026 on the test pages, 0.015 on the training pages):

| Setting | Test pooled F1 | P | R | Training F1 (macro) |
|---|---|---|---|---|
| Full (`rescorer_yvsX_light`) | 0.909 | 0.941 | 0.880 | 0.919 |
| First stage alone (YOLO11x, light lines) | 0.841 | 0.849 | 0.833 | 0.868 |
| Five views (`rescorer_yvsF_light`) | 0.887 | 0.897 | 0.877 | 0.905 |
| Without the light-line correction (`rescorer_yvsX`) | 0.906 | 0.929 | 0.883 | 0.918 |
| Without pipe tokens (`rescorer_yvsXnoline_light`) | 0.861 | 0.934 | 0.798 | 0.885 |
| Without text tokens (`rescorer_yvsXnotext_light`) | 0.896 | 0.923 | 0.872 | 0.903 |
| Without both (`rescorer_yvsXnolt_light`) | 0.891 | 0.916 | 0.867 | 0.896 |
| Without the P&ID pretraining (`rescorer_yvsXnopre_light`) | 0.884 | 0.963 | 0.817 | 0.886 |
| ConvNeXt-Tiny crop encoder, ImageNet (`rescorer_yvsXcn_light`) | 0.887 | 0.929 | 0.848 | 0.892 |

**End-to-end baselines with the components of the official version (21 December 2026, `cmp53.py` in WORK).** The
symbols of Faster R-CNN and of YOLO11x (COCO, 40 training pages, light-line pages re-predicted; raw predictions of
`WORK/baselines/<kind>light_<k>.json`) put into the same pipeline (ConvNeXt-Small pipe and junction U-Nets, lines 40 / 48,
branch tracing, `tol=10, pad=10`, xcross, the graph classifier retrained on the detector's own training symbols, degree-2
merge). Each detector's graph-symbol score threshold and graph-classifier threshold were chosen on the training pages out
of fold by the edge F1 (Faster R-CNN 0.6 / 0.1, training edge 0.724; YOLO11x 0.2 / 0.2, 0.720; ours 0.769). Test pages
once (`../pipeline_v3_baseline_{frcnn,yolo}/`, symbols `../symbol_detection/*_predictions_baseline_<kind>light_graph.json`):

| Symbols from | Edge P / R / F1 (pooled) | Pair P / R / F1 (pooled) | Lines F1 |
|---|---|---|---|
| Ours (official, seed 0) | 0.788 / 0.705 / **0.741** (0.689) | 0.852 / 0.706 / **0.753** (0.632) | 0.871 |
| Ours, three seeds | 0.739 +- 0.006 | 0.741 +- 0.012 | 0.870 |
| Faster R-CNN | 0.773 / 0.701 / 0.731 (0.670) | 0.835 / 0.669 / 0.720 (0.601) | 0.868 |
| YOLO11x | 0.736 / 0.674 / 0.701 (0.643) | 0.768 / 0.657 / 0.695 (0.568) | 0.871 |

These replace the earlier Faster R-CNN row (edge 0.709, older pipe U-Net and graph classifier). The baselines were run
with seed 0 only.

Tried on 22 December 2026, not used (training pages, three seeds where noted): an exponential moving average of the
re-scorer's weights during training (`REL_EMA=0.998`, one model; tags `v3_yvsXe[_seed1/2]`): training symbols F1 (macro)
0.902 -> 0.899 and edge F1 0.744 -> 0.727 (3-seed means), test pages 0.884 +- 0.026 -> 0.894 +- 0.014 (pooled), not used
because the training pages decide; the graph classifier's hyper-parameters (`GC_PARAMS`, 12 settings): training edge F1
0.769 -> at most 0.770, within noise.
Test-time flips of single models, no training (22 December 2026), not used: the re-scorer with up-down flips as well
(`REL_TTA=4`, `repredict_tta.py`, tag `v3_yvsXt`): training symbols 0.919 -> 0.915, edge 0.769 -> 0.765; the pipe U-Net
with the 8 rotations / flips of each window (`PIPE_TTA=8`, maps in `WORK/pipe_seg_cnxsTtta`), line thresholds 30 to 80
re-chosen: training edge F1 at most 0.763.
Re-scorer training aimed at large equipment (22-23 December 2026, three seeds): a size-weighted loss (`REL_SIZEW=2`:
weight 3 for candidates with a long side of at least 160 px; tags `v3_yvsXw[_seed1/2]`): training symbols 0.902 ->
0.903, edge 0.744 -> 0.758 (3-seed means; the edge gain is mostly seed 2), test pages symbols 0.886 +- 0.017, edge 0.736
+- 0.002, pair 0.739 +- 0.002 (official 0.884 / 0.739 / 0.741); the differences are within the seed variation (training
edge F1 differs by about 0.03 between seeds), so the official version was kept. 96 px crops (`CNN_S=96`, `v3_yvsXc`, two
seeds): training symbols 0.888 / 0.891, edge 0.725 / 0.740, lower; not used.
An auxiliary class head on the re-scorer's candidate tokens (`REL_CLSW=0.5`: cross-entropy over the 63 classes of the
training pages for candidates with IoU >= 0.5; tags `v3_yvsXk[_seed1/2]`, 23 December 2026): training symbols 0.902 ->
0.897, edge 0.744 -> 0.745 (3-seed means), test symbols 0.884 -> 0.870; not used.
The ConvNeXt-Small pipe U-Net retrained with appearance augmentation (`PIPE_AUG=1`: random scale, ink darkness, blur
and noise of the training tiles; otherwise the official recipe, 4 folds + A, `WORK/pipe_seg_cnxsTaug`), line thresholds
re-chosen over 8 settings: training lines F1 0.851 -> 0.852 to 0.859, edge F1 0.769 -> at most 0.761; not used.
Text tokens with four content features (`REL_TXF=1`: an equipment word such as PUMP, TANK or BREAKER, a tag-like letters-
then-digits pattern, a dash, the share of upper-case letters; `rel_prep_full.py` -> `rel_data_yvsFXT*`, tags `v3_yvsXtx`,
`v3_yvsXt_seed1/2`, 24 December 2026): training symbols 0.902 -> 0.891, edge 0.744 -> 0.735 (3-seed means), test symbols
0.884 -> 0.876; not used.

Learned step 9 without the assembler rules (`pairs_learned.py`): for each graph symbol, minimum-cost paths over the 4x
max-pooled pipe probability map to the other symbols (other boxes blocked), the 6 or 12 cheapest targets as candidate
pairs, 26 measurements along the path (cost, gaps, turns, turns at four-way pipe points without a junction, the junction
U-Net's values, symbol scores and sizes, cost ranks), a gradient-boosting classifier trained out of fold on the 4
detector folds, threshold on the training pair F1. Only symbol pairs (no junctions, so no edge F1).

| Step 9 | Candidate recall (matched reference pairs in the candidates, training) | Training pair F1 | Test pair F1 |
|---|---|---|---|
| Rule-based assembler + graph classifier (current) | - | **0.720** | **0.741** |
| Learned pairs, 6 targets per symbol | 2,267 / 2,779 | 0.603 | 0.553 |
| Learned pairs, 12 targets, four-way-point turns | 2,563 / 2,779 | 0.602 | 0.545 |

The learned version is 0.12 lower on the training pages; more candidates did not help, the classifier cannot separate the
paths. Not used.

## Symbol classifier and text, 30 December 2026 (not used)

The symbol classifier (ConvNeXt-Tiny, `train_classifier_train_pages.py`) was compared out of fold on the 40 training
pages with `classifier_cv.py` (4 detector folds by document; each variant with 3 seeds): the classes of the out-of-fold
detector boxes (`oof_predictions_rescorer_yvsX_light.json`) with the PP-OCRv5 text, scored by `eval/score.py symbols
--classes --pages train` (class F1 and fault-tree type F1, macro over pages, as on the test pages). Caches from
`classifier_cache.py`. The rule was the one of the re-scorer: both F1 must rise beyond the seed spread.

| Classifier variant (training pages, out of fold, 3-seed mean) | Class F1 | Fault-tree type F1 | Actuator accuracy (reference boxes) |
|---|---|---|---|
| Official recipe, labels with the reviewed classes (128 px, reference text in training) | 0.791 +- 0.006 | 0.777 +- 0.008 | 0.911 |
| Context words from the PP-OCRv5 text in training too | 0.792 | 0.778 | 0.913 |
| 192 px crops | 0.785 | 0.788 | 0.922 |
| 192 px, 60 epochs (3 seeds) | 0.788 | 0.790 | 0.923 |
| 192 px + the matched out-of-fold detector boxes added to training (`CLS_DETAUG=1`) | 0.790 | 0.793 | 0.919 |
| 60 epochs | 0.793 | 0.783 | 0.912 |
| ConvNeXt-Small backbone (1 seed) | 0.777 | 0.760 | 0.914 |
| Legend symbols repeated 4 / 8 times (`CLS_LEGREP`) | 0.781 / 0.780 | 0.778 / 0.780 | 0.910 / 0.907 |
| Class weights (n / n_max) ^ -0.5 (`CLS_WPOW=0.5`) | 0.784 | 0.782 | 0.908 |
| Logit adjustment in training (`CLS_LA=1`, Menon et al. 2021) | 0.22 | 0.27 | - |
| The same model averaged over three crop margins (0.08, 0.15, 0.25; 1 seed, against 0.797 without) | 0.789 | 0.794 | - |

None was used: the 192 px crops raise the actuator accuracy and the fault-tree type F1 (+0.016), but not the class F1.
Logit adjustment collides with the label smoothing of the recipe (the smoothing targets push the raw logits of the rare
classes up); applied after training to the saved probabilities it lowers the class accuracy too (0.877 -> 0.870 at tau
0.25). On the test pages the 192 px + detector-box variant gives class F1 0.711 +- 0.003 and fault-tree type F1 0.708 +-
0.005 (3 seeds), the official recipe 0.707 +- 0.003 and 0.708 +- 0.012 (seed 0, the reported model: 0.710 and 0.695;
seeds 1 and 2 in `test_predictions_rescorer_yvsX_light_classes_clsseed{1,2}.json`).

Why the classifier is weaker on the test pages (class F1 0.79 on the training pages, 0.71 on the test pages): 266 of the
1,768 test boxes (15%) are of classes with fewer than 5 boxes on the training pages, 171 of classes with none (butterfly
valves 92, motors 17, `OTHER` 14, pilot relief valves 12, generators 10, ...), for which only the few legend symbols
exist. The training-page analogue (130 held-out boxes of classes with fewer than 5 boxes in the other folds) is 42%
right, the other boxes 92%. Labelled pages with these classes would help most.

Text: a correction of the PP-OCRv5 readings with the vocabulary of the reference text of the other folds (words of the
same length within one or two substitutions, cheaper for confusions such as C/E, I/1, O/0, T/L): training read rate
(pooled, out of fold) 0.755 without, 0.755 at best and down to 0.676 with it; the words and tags of one document do not
carry over to another. Not used.

## Commands (from `experiments/code/`)

```
python fr_views.py 0 && python rel_prep_full.py fr           # Faster R-CNN views (training pages out of fold), WORK/rel_data_frs
E="REL_STAGEEMB=1 REL_CVCROP=1 REL_CASC=avg_first REL_DATA=rel_data_frs REL_FOLDS=det4"
env $E python rel_model2.py fold <0..3|full> 0 v3_frs0 wpre stages=2
env $E python frs_light.py v3_frs0 0
env $E python export_selection_ext.py frs0_light v3_frs0_light full=v3_frs0_light     # symbol output (score >= 0.2)
# graph operating point: the same predictions at score >= 0.02 -> {oof,test}_predictions_rescorer_frs0_light_graph.json
PIPE_TAG=_r34T PIPE_ROTAUG=1 PIPE_FOLDS=4 PIPE_ENC=34 PIPE_COORD=1 PIPE_T=1024 PIPE_BS=4 PIPE_IT=12000 python pipe_seg.py train <-F0..-F3|A> 0; ... predict 0
PIPE_TAG=_jct PIPE_ROTAUG=1 PIPE_FOLDS=4 PIPE_ENC=34 PIPE_COORD=1 PIPE_JCT=1 PIPE_T=640 PIPE_IT=10000 python pipe_seg.py train <-F0..-F3|A> 0; ... predict 0
python export_lines_v2.py WORK/pipe_seg_r34T ../results/symbol_detection/oof_predictions_rescorer_v2.json <train lines dir> train
LINES_UNET=pipe_seg_r34T JCT_MAPS=pipe_seg_jct python graph_clean.py train ../results/symbol_detection/oof_predictions_rescorer_frs0_light_graph.json <train lines dir> WORK/graph_clean/rescorer_frs0_light_graph_r34T_jct.pkl
CLS_ARCH=convnext_tiny python train_classifier_train_pages.py --cache WORK/clf_cache --save WORK/classifier_train_pages_convnext.pt
python classify_preds.py ../results/symbol_detection/test_predictions_rescorer_yvsX_light.json WORK/classifier_train_pages_convnext.pt ../results/symbol_detection/test_predictions_rescorer_yvsX_light_classes.json
# classifier variants of 30 December: python classifier_cache.py WORK/clf_cache2_ocr192 ocr 192; CLS_ARCH=convnext_tiny CLS_DETAUG=1 python classifier_cv.py ocr192da WORK/clf_cache2_ocr192 <seed>
python branch_trace.py pipe_seg_jct <train lines dir> ../results/symbol_detection/oof_predictions_rescorer_frs0_light_graph.json <traced train lines dir> train 0.5 20
LINES_UNET=pipe_seg_r34T JCT_MAPS=pipe_seg_jct python graph_clean.py train ../results/symbol_detection/oof_predictions_rescorer_frs0_light_graph.json <traced train lines dir> WORK/graph_clean/rescorer_frs0_light_graph_r34T_jct_bt.pkl
# add "contract": True to the model file -> WORK/graph_clean/rescorer_frs0_light_graph_r34T_jct_bt_c.pkl
LINES_UNET=pipe_seg_r34T PIPE_COORD=1 PIPE_ENC=34 JCT_MAPS=pipe_seg_jct BRANCH_TRACE=pipe_seg_jct GRAPH_CLEAN=WORK/graph_clean/rescorer_frs0_light_graph_r34T_jct_bt_c.pkl \
  python pipeline.py --test-pages --v2 --light --symbols ../results/symbol_detection/test_predictions_rescorer_frs0_light_graph.json --out ../results/pipeline_v3
LINES_UNET=pipe_seg_r34T JCT_MAPS=pipe_seg_jct python ../eval/score.py graph --symbols ../results/symbol_detection/test_predictions_rescorer_frs0_light_graph.json \
  --lines ../results/pipeline_v3 --xcross --light --clean WORK/graph_clean/rescorer_frs0_light_graph_r34T_jct_bt_c.pkl
```

`scores/` holds the JSON of the `eval/score.py` runs above (per page and mean); `scores/symbols.json` is the symbol
output (score >= 0.2) with the classes of the ConvNeXt-Tiny classifier.
