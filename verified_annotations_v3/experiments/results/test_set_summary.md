# Results on the 25 test pages

Every number is computed with [`../eval/score.py`](../eval/score.py) on the 25 `B_test` pages of `split.json` (macro over pages unless stated; TP / FP / FN summed). Details and commands: the README of each folder.

Rows marked v2 are the second version of the pipeline ([`pipeline_v2/README.md`](pipeline_v2/README.md)). Its choices were all made on the training pages; the test pages were scored once afterwards. The first-version rows are unchanged.

## Symbols (IoU >= 0.5)

| Method | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| relational re-scorer (task 1) | 0.943 | 0.809 | **0.861** | 1426 | 78 | 342 |
| v2: the same re-scorer, 5 random seeds averaged | 0.940 | 0.805 | **0.853** | 1426 | 86 | 342 |
| base detector fine-tuned on the training pages (task 2) | 0.803 | 0.708 | **0.728** | 1179 | 276 | 589 |
| base detector (soup5), score >= 0.50 | 0.742 | 0.708 | **0.704** | 1183 | 414 | 585 |

Candidate coverage (a candidate with IoU >= 0.5): base detector alone 0.831, all 7 views 0.942 (macro; 0.812 and 0.934 of all boxes).

Standard detectors and one model per component (added 7 December 2026, after the first test scores; † = chosen after
the standard detectors' test scores were seen, every choice still on the training pages out of fold; details in
[`symbol_detection/README.md`](symbol_detection/README.md#comparison-with-standard-detectors-added-7-december-2026-reported-apart)):

| Method (one model trained on all 40 training pages per component) | Training F1 (out of fold) | P | R | F1 | Pooled F1 | FP | FN |
|---|---|---|---|---|---|---|---|
| Faster R-CNN R50-FPN v2, COCO, 640 px tiles | 0.870 | 0.912 | 0.855 | **0.879** | 0.840 | 230 | 320 |
| YOLO11x, COCO, 640 px tiles | 0.869 | 0.901 | 0.863 | **0.877** | 0.842 | 253 | 298 |
| relational re-scorer, single model, selection of task 1 | 0.789 | 0.935 | 0.807 | **0.852** | 0.868 | 101 | 335 |
| relational re-scorer, single model, selection on the 4 folds of the baselines | 0.768 | 0.935 | 0.788 | **0.839** | 0.853 | 101 | 379 |
| relational re-scorer, single model, wider grid † | 0.832 | 0.904 | 0.859 | **0.871** | 0.876 | 166 | 261 |
| YOLO11x + the re-scorer's boxes it lacks † (best training F1) | 0.892 | 0.900 | 0.892 | **0.891** | 0.854 | 267 | 252 |
| Faster R-CNN + the re-scorer's boxes it lacks † | 0.889 | 0.905 | 0.910 | **0.905** | 0.864 | 269 | 219 |

Third version of the pipeline (added 7-8 December 2026, reported apart; [`pipeline_v3/README.md`](pipeline_v3/README.md)):
one model per component, no averaging or fusion of models. The relational re-scorer decides on the Faster R-CNN
candidates (symbol output at score >= 0.2, the graph's symbols at >= 0.02, both chosen on the training pages), with the
light-line correction for the detector; a ResNet34 U-Net with page-position inputs and 1024 px training tiles; a classifier that drops dangling
graph edges, with the junction maps of a second U-Net among its features, which also guide the tracing of missing
branch lines; a ConvNeXt-Tiny symbol classifier.

| Third version | Symbols P / R / F1 | Class F1 / fault-tree type F1 | Lines F1 | Edge P / R / F1 | Pair P / R / F1 |
|---|---|---|---|---|---|
| test pages | 0.957 / 0.870 / **0.906** | 0.678 / 0.671 | 0.846 | 0.757 / 0.701 / **0.724** | 0.827 / 0.689 / **0.730** |
| same pipeline, Faster R-CNN symbols alone (variant) | 0.914 / 0.882 / 0.895 | - | 0.829 | 0.709 | 0.710 |
| fusion with the Faster R-CNN boxes (variant, two detectors combined) | 0.919 / 0.909 / 0.912 | 0.676 / 0.673 | 0.845 | 0.742 | 0.730 |

## Node categories of the pipeline graph (`graph_llm.json`)

The category of each detected symbol comes from the symbol classifier trained on the training pages only. Scored with
`eval/score.py symbols --classes`: a detected box counts only when it also has the class of the reference box. The
pipeline gives no actuator, so the fault-tree type of a box is known only when its class alone determines it.

| Pipeline | box F1 | class P | class R | class F1 | fault-tree type F1 |
|---|---|---|---|---|---|
| first version | 0.861 | 0.730 | 0.647 | **0.679** | 0.291 |
| v2 | 0.853 | 0.724 | 0.650 | **0.678** | 0.291 |

Class and fault-tree type scores re-scored on 8 December 2026 against the reviewed symbol classes (`../../symbol_classes/review_decisions.csv`).

## Text (PP-OCRv5 on the pages, task 3)

| Lines | det P | det R | det F1 | exact | CER | direction | read rate |
|---|---|---|---|---|---|---|---|
| all | 0.485 | 0.845 | 0.584 | 0.923 | 0.026 | 0.963 | 0.873 |
| horizontal | 0.562 | 0.809 | 0.596 | 0.934 | 0.020 | 0.938 | 0.873 |
| vertical | 0.270 | 0.867 | 0.367 | 0.922 | 0.029 | 0.980 | 0.859 |

## Pipe lines (count F1 within 8 px and 10 degrees, against `gt_lines/`)

| Method | P | R | F1 |
|---|---|---|---|
| U-Net + horizontal / vertical segments (pipeline) | 0.801 | 0.692 | **0.710** |
| v2: rotated-tile U-Net + horizontal / vertical and slanted segments, isolated pieces dropped | 0.774 | 0.763 | **0.737** |
| v2 + light-line correction (added after the test pages were scored) | 0.837 | 0.872 | **0.842** |

## Graph

| Symbols | Lines | Assembler | Edge P | Edge R | Edge F1 | Sheet-exact | Pair P | Pair R | Pair F1 |
|---|---|---|---|---|---|---|---|---|---|
| pipeline | pipeline | topo.build | 0.516 | 0.533 | 0.519 | 0 of 25 | 0.691 | 0.487 | 0.535 |
| reference | pipeline | topo.build | 0.628 | 0.616 | 0.607 | 0 of 25 | 0.760 | 0.617 | 0.654 |
| pipeline | reference | topo.build | 0.706 | 0.721 | 0.713 | 1 of 25 | 0.803 | 0.662 | 0.681 |
| reference | reference | topo.build | 0.907 | 0.942 | 0.924 | 6 of 25 | 0.865 | 0.968 | 0.907 |
| reference | reference | no dot test | 0.777 | 0.872 | 0.820 | 1 of 25 | 0.694 | 0.982 | 0.798 |
| v2 pipeline | v2 pipeline | topo.build + xcross | 0.554 | 0.596 | **0.570** | 0 of 25 | 0.721 | 0.562 | **0.612** |
| reference | v2 pipeline | topo.build + xcross | 0.657 | 0.695 | 0.671 | 0 of 25 | 0.809 | 0.709 | 0.748 |
| v2 pipeline | reference | topo.build + xcross | 0.739 | 0.738 | 0.738 | 2 of 25 | 0.887 | 0.665 | 0.729 |
| reference | reference | topo.build + xcross | 0.943 | 0.960 | 0.951 | 10 of 25 | 0.959 | 0.963 | 0.960 |
| v2 pipeline | v2 + light-line correction * | topo.build + xcross | 0.604 | 0.646 | **0.620** | 0 of 25 | 0.809 | 0.584 | **0.646** |
| reference | v2 + light-line correction * | topo.build + xcross | 0.762 | 0.798 | 0.775 | 0 of 25 | 0.920 | 0.817 | 0.857 |

\* Added after the test pages were scored ([`pipeline_v2_light/README.md`](pipeline_v2_light/README.md)): pages with
light, thin pipe lines are darkened before the line extraction (rule set on the training pages; it selects 4 test pages).

## Baselines with open-weight vision-language models (task 9)

Details in [`llm/README.md`](llm/README.md). Same prompts, images and scoring for every model.

| Model | B4 exact | B4 CER | B1 class (zero-shot / legend) | B1 actuator (zero-shot / legend) | B3 pair P / R / F1 |
|---|---|---|---|---|---|
| Qwen3-VL-8B | 0.857 | 0.072 | 0.277 / 0.267 | 0.420 / 0.452 | 0.215 / 0.101 / 0.136 |
| Qwen3-VL-8B, repetition penalty 1.05 | | | | | 0.281 / 0.130 / 0.172 |
| Qwen2.5-VL-7B | 0.751 | 0.210 | 0.114 / 0.077 | 0.016 / 0.006 | 0.373 / 0.087 / 0.131 |
| InternVL3.5-8B | 0.421 | 0.464 | 0.128 / 0.084 | 0.498 / 0.573 | 0.466 / 0.191 / 0.262 |
| Gemma-3-12B | 0.530 | 0.363 | 0.165 / 0.074 | 0.424 / 0.166 | 0.233 / 0.137 / 0.164 |
| LLaVA-OneVision-7B | 0.070 | 0.927 | 0.003 / 0.008 | 0.101 / 0.137 | 0.029 / 0.008 / 0.013 |
| Llama-3.2-11B-Vision | 0.062 | 0.892 | 0.002 / 0.011 | 0.005 / 0.016 | 0.073 / 0.031 / 0.042 |
| PP-OCRv5 on the B4 crops | 0.914 | 0.035 | | | |
| this pipeline's assembler on the reference symbols and lines | | | | | 0.865 / 0.968 / 0.907 |

## Per page (first version; the second version per page: [`pipeline_v2/README.md`](pipeline_v2/README.md))

| Page | Symbols F1: re-scorer | fine-tuned | base | Text exact | Read rate | Lines F1 | Edge F1: pipeline | pipeline symbols + reference lines | reference |
|---|---|---|---|---|---|---|---|---|---|
| AC Power_APR1400 | 0.866 | 0.261 | 0.292 | 0.969 | 0.927 | 0.503 | 0.321 | 0.495 | 0.649 |
| AFW (Brain Wood) | 0.937 | 0.848 | 0.780 | 0.818 | 0.750 | 0.886 | 0.571 | 0.746 | 0.876 |
| AFW (Cristal River)_p1 | 0.957 | 0.868 | 0.750 | 0.939 | 0.941 | 0.913 | 0.703 | 0.823 | 0.919 |
| AFW (Cristal River)_p2 | 0.966 | 0.852 | 0.845 | 0.931 | 0.938 | 0.982 | 0.846 | 0.853 | 0.960 |
| AFW (Davis -Besse) | 0.982 | 0.957 | 0.957 | 0.857 | 0.857 | 0.935 | 0.694 | 0.747 | 0.833 |
| AFW (ST. LUCIE) | 1.000 | 0.893 | 0.885 | 0.806 | 0.703 | 0.955 | 0.788 | 0.854 | 0.854 |
| AFW (Turkey Point) | 0.977 | 0.881 | 0.832 | 0.883 | 0.737 | 0.819 | 0.680 | 0.810 | 0.867 |
| AFW (Vogtle) | 0.890 | 0.920 | 0.901 | 0.500 | 0.418 | 0.741 | 0.437 | 0.736 | 0.895 |
| AFW_APR1400 | 0.790 | 0.894 | 0.881 | 0.989 | 0.786 | 0.000 | 0.000 | 0.573 | 1.000 |
| AFW_INL_System Study | 1.000 | 0.725 | 0.729 | 0.933 | 0.938 | 0.560 | 0.483 | 1.000 | 1.000 |
| CCWS_APR1400 | 0.580 | 0.604 | 0.576 | 0.964 | 0.792 | 0.014 | 0.000 | 0.505 | 0.983 |
| CSS (NUREG/CR-4550) | 0.980 | 0.692 | 0.706 | 1.000 | 1.000 | 0.907 | 0.907 | 0.976 | 1.000 |
| Charging pump cooling system (NUREG/CR-4550) | 0.994 | 0.945 | 0.929 | 0.955 | 0.910 | 0.852 | 0.825 | 0.944 | 0.979 |
| Compressed Air system_(Surry) FSAR | 0.811 | 0.588 | 0.468 | 0.983 | 0.984 | 0.860 | 0.769 | 0.783 | 0.958 |
| ECWS_APR1400 | 0.838 | 0.652 | 0.740 | 0.990 | 0.916 | 0.953 | 0.540 | 0.633 | 1.000 |
| EPS (NUREG/CR-4550)_p1 | 0.721 | 0.564 | 0.541 | 0.905 | 0.873 | 0.667 | 0.279 | 0.414 | 0.914 |
| EPS (NUREG/CR-4550)_p2 | 0.706 | 0.600 | 0.522 | 0.870 | 0.880 | 0.734 | 0.321 | 0.560 | 1.000 |
| ESW_APR1400 | 0.406 | 0.729 | 0.721 | 1.000 | 1.000 | 0.000 | 0.000 | 0.171 | 0.943 |
| Instrument Air (APR1400) | 0.901 | 0.788 | 0.745 | 0.991 | 0.992 | 0.739 | 0.754 | 0.902 | 1.000 |
| LPI-LPR (NUREG/CR-4550) | 0.988 | 0.930 | 0.920 | 0.955 | 0.825 | 0.942 | 0.798 | 0.909 | 0.932 |
| Power conversion system (NuScale) | 0.892 | 0.454 | 0.436 | 1.000 | 0.967 | 0.796 | 0.384 | 0.753 | 0.989 |
| RCS-POSRV (APR1400) | 0.763 | 0.344 | 0.314 | 0.892 | 0.862 | 0.587 | 0.265 | 0.499 | 0.822 |
| RHR_(Surry) FSAR | 0.857 | 0.585 | 0.511 | 1.000 | 1.000 | 0.936 | 0.667 | 0.795 | 0.930 |
| SWS_(Surry) FSAR | 0.807 | 0.864 | 0.871 | 0.966 | 0.940 | 0.788 | 0.486 | 0.712 | 0.980 |
| Steam and Power Conversion System (ABWR) | 0.906 | 0.770 | 0.749 | 0.982 | 0.893 | 0.692 | 0.463 | 0.622 | 0.808 |
