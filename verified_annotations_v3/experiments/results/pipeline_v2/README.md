# Second version of the pipeline on the 25 test pages

The same outputs as [`../pipeline/`](../pipeline/) (first version, task 4; kept unchanged), from
`python pipeline.py --test-pages --v2 --out ../results/pipeline_v2` (from `experiments/code/`, about 1.5 min). Every
choice of the second version was made on the 40 training pages only, with out-of-fold predictions; the test pages
were scored once, after all choices were fixed.

## What changed

| Stage | First version | Second version | Code |
|---|---|---|---|
| Pipe U-Net | ResNet18 U-Net; test pages: mean of the two fold models | trained with half of the tiles rotated by a random angle in [-45, 45] degrees (it then also marks slanted pipes); test pages: one model trained on all 40 training pages (`WORK/pipe_seg_rot4/unet_A.pt`) | `pipe_seg.py` (`PIPE_ROTAUG=1`, `PIPE_FOLDS=4`) |
| Pipe segments | horizontal / vertical, probability >= 128/255, >= 30 px | horizontal / vertical at >= 20/255 and >= 25 px, plus the slanted pieces of the traced skeleton, minus isolated short pieces (< 120 px, no end within 15 px of a segment or a symbol box) | `lines2.py`, `lines_vec.py` |
| X crossings | connected if the dot test of `topo.build` finds a filled dot (ink along the image diagonals) | connected if the contiguous ink along the bisectors of the two pipes is >= 3 stroke widths; passed to the unchanged `topo.build` as crossing decisions | `xcross.py` |
| Symbols | re-scorer, 5 fold models | the same re-scorer trained with 5 random seeds, 25 models averaged | `export_detection_v2.py` |

Not used, because they did not help on the training pages:
- Treating a plain crossing as connected on pages that draw hop-overs (edge F1 0.952 -> 0.948 on the reference inputs).
- A hysteresis threshold that keeps faint pipe pixels connected to strong ones (edge F1 0.756 -> 0.735 to 0.741).
- Larger snapping distances.
- Pure skeleton vectorization of all pipes.

Training the U-Net on 30 pages per fold (4 folds) scored the same as training it on 14 or 26 pages (2 folds): line F1
0.818 out of fold in both cases.

## Training pages (40, out of fold): the numbers the choices were made on

`train_oof/` holds the lines of the second version and their scores. The lines come from the out-of-fold maps of the
rotated-tile U-Net (2 folds) and the out-of-fold symbols (`export_lines_v2.py`). The first version uses
`pipeline.pipe_lines` on the out-of-fold maps of the first U-Net, with `topo.build`.

| | First version | Second version |
|---|---|---|
| Symbols F1 (`oof_predictions_rescorer*.json`) | 0.789 | 0.843 |
| Lines P / R / F1 | 0.783 / 0.795 / 0.781 | 0.776 / 0.873 / 0.815 |
| Graph, reference symbols and lines: edge F1 / pair F1 / sheet-exact | 0.952 / 0.953 / 18 of 40 | 0.966 / 0.966 / 23 of 40 |
| Graph, reference symbols, pipeline lines: edge F1 / pair F1 | 0.656 / 0.757 | 0.751 / 0.848 |
| Graph, pipeline symbols and lines: edge F1 / pair F1 | 0.500 / 0.492 | 0.608 / 0.622 |

## Test pages (25), scored once

`scores/` holds the JSON of every `eval/score.py` run below (per page and mean).

| | First version | Second version |
|---|---|---|
| Symbols P / R / F1 | 0.943 / 0.809 / **0.861** | 0.940 / 0.805 / **0.853** |
| Lines P / R / F1 | 0.801 / 0.692 / **0.710** | 0.774 / 0.763 / **0.737** |

| Symbols | Lines | Edge F1 v1 | Edge F1 v2 | Sheet-exact v1 | Sheet-exact v2 | Pair F1 v1 | Pair F1 v2 |
|---|---|---|---|---|---|---|---|
| pipeline | pipeline | 0.519 | **0.570** | 0 of 25 | 0 of 25 | 0.535 | **0.612** |
| reference | pipeline | 0.607 | 0.671 | 0 of 25 | 0 of 25 | 0.654 | 0.748 |
| pipeline | reference | 0.713 | 0.738 | 1 of 25 | 2 of 25 | 0.681 | 0.729 |
| reference | reference | 0.924 | 0.951 | 6 of 25 | 10 of 25 | 0.907 | 0.960 |

Each first-version cell uses the first version of every stage (the table of [`../pipeline/`](../pipeline/README.md)).
Each second-version cell uses the second version of every stage, including the crossing decisions
(`score.py graph --xcross`). With reference symbols and pipeline lines, edge F1 rises from 0.607 to 0.671. The new
lines alone give 0.656 (with the dot test of `topo.build`); the crossing decisions add the rest.

The seed ensemble does not carry over to the test pages (0.861 -> 0.853). Out of fold, each training page is predicted
by one model per seed, so averaging the seeds adds an ensemble there (0.789 -> 0.843). The test pages were already the
mean of 5 fold models in the first version.

The three APR1400 test pages drawn with very thin lines (`AFW_APR1400`, `CCWS_APR1400`, `ESW_APR1400`) still get
almost no pipe segments (1, 1 and 6), because the U-Net marks almost none of their ink as pipe.

Commands (from `experiments/eval/`):

    python score.py symbols --pred ../results/symbol_detection/test_predictions_rescorer_v2.json
    python score.py lines   --pred ../results/pipeline_v2
    python score.py graph   --symbols ../results/symbol_detection/test_predictions_rescorer_v2.json --lines ../results/pipeline_v2 --xcross
    python score.py graph   --symbols gt --lines ../results/pipeline_v2 --xcross     # and with --lines gt
    # training pages: add --pages train, and use ../results/symbol_detection/oof_predictions_rescorer_v2.json and ../results/pipeline_v2/train_oof/lines

## Per page (test)

The last column is the second-version assembler on the reference symbols and lines.

| Page | Symbols F1 v1 | Symbols F1 v2 | Lines F1 v1 | Lines F1 v2 | Edge F1 v1 | Edge F1 v2 | Pair F1 v1 | Pair F1 v2 | Edge F1, reference inputs |
|---|---|---|---|---|---|---|---|---|---|
| AC Power_APR1400 | 0.866 | 0.865 | 0.503 | 0.672 | 0.321 | 0.361 | 0.307 | 0.353 | 0.653 |
| AFW (Brain Wood) | 0.937 | 0.937 | 0.886 | 0.886 | 0.571 | 0.757 | 0.662 | 0.744 | 0.874 |
| AFW (Cristal River)_p1 | 0.957 | 0.986 | 0.913 | 0.905 | 0.703 | 0.822 | 0.742 | 0.885 | 1.000 |
| AFW (Cristal River)_p2 | 0.966 | 0.966 | 0.982 | 0.941 | 0.846 | 0.824 | 0.889 | 0.889 | 1.000 |
| AFW (Davis -Besse) | 0.982 | 0.982 | 0.935 | 0.959 | 0.694 | 0.757 | 0.603 | 0.696 | 0.967 |
| AFW (ST. LUCIE) | 1.000 | 1.000 | 0.955 | 0.929 | 0.788 | 0.871 | 0.724 | 0.980 | 1.000 |
| AFW (Turkey Point) | 0.977 | 0.977 | 0.819 | 0.940 | 0.680 | 0.789 | 0.698 | 0.775 | 0.963 |
| AFW (Vogtle) | 0.890 | 0.898 | 0.741 | 0.899 | 0.437 | 0.621 | 0.553 | 0.721 | 0.976 |
| AFW_APR1400 | 0.790 | 0.819 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| AFW_INL_System Study | 1.000 | 1.000 | 0.560 | 0.617 | 0.483 | 0.440 | 0.800 | 0.884 | 1.000 |
| CCWS_APR1400 | 0.580 | 0.598 | 0.014 | 0.007 | 0.000 | 0.000 | 0.000 | 0.000 | 0.983 |
| CSS (NUREG/CR-4550) | 0.980 | 0.980 | 0.907 | 0.926 | 0.907 | 0.929 | 0.988 | 0.988 | 1.000 |
| Charging pump cooling system (NUREG/CR-4550) | 0.994 | 0.989 | 0.852 | 0.883 | 0.825 | 0.877 | 0.922 | 0.933 | 1.000 |
| Compressed Air system_(Surry) FSAR | 0.811 | 0.827 | 0.860 | 0.863 | 0.769 | 0.742 | 0.796 | 0.870 | 0.958 |
| ECWS_APR1400 | 0.838 | 0.830 | 0.953 | 0.963 | 0.540 | 0.628 | 0.411 | 0.643 | 1.000 |
| EPS (NUREG/CR-4550)_p1 | 0.721 | 0.673 | 0.667 | 0.746 | 0.279 | 0.308 | 0.203 | 0.329 | 0.929 |
| EPS (NUREG/CR-4550)_p2 | 0.706 | 0.533 | 0.734 | 0.644 | 0.321 | 0.414 | 0.333 | 0.375 | 1.000 |
| ESW_APR1400 | 0.406 | 0.413 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.943 |
| Instrument Air (APR1400) | 0.901 | 0.901 | 0.739 | 0.753 | 0.754 | 0.788 | 0.793 | 0.800 | 1.000 |
| LPI-LPR (NUREG/CR-4550) | 0.988 | 0.988 | 0.942 | 0.932 | 0.798 | 0.793 | 0.806 | 0.857 | 0.966 |
| Power conversion system (NuScale) | 0.892 | 0.881 | 0.796 | 0.773 | 0.384 | 0.424 | 0.599 | 0.755 | 0.989 |
| RCS-POSRV (APR1400) | 0.763 | 0.746 | 0.587 | 0.615 | 0.265 | 0.365 | 0.124 | 0.167 | 0.792 |
| RHR_(Surry) FSAR | 0.857 | 0.857 | 0.936 | 0.936 | 0.667 | 0.750 | 0.491 | 0.606 | 0.988 |
| SWS_(Surry) FSAR | 0.807 | 0.787 | 0.788 | 0.877 | 0.486 | 0.530 | 0.364 | 0.385 | 0.961 |
| Steam and Power Conversion System (ABWR) | 0.906 | 0.894 | 0.692 | 0.758 | 0.463 | 0.460 | 0.558 | 0.667 | 0.833 |
