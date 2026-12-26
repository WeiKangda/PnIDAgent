# Paper tables and figures

Tables and figures of the paper for the official third version (`../results/pipeline_v3/README.md`), with the scripts that
make them. Every number is recomputed from the files of this repository with the scorer of the paper
(`../eval/score.py`); no model is run.

```
python collect_numbers.py      # -> numbers.json (about 4 minutes)
python make_tables.py          # -> tables.md, tables.tex (booktabs)
python make_figures.py         # -> figures/fig_*.pdf, .png
python make_qualitative.py && python make_qualitative.py --compose   # -> figures/qualitative/*.jpg, figures/fig_qual_*.pdf, .png
```

## Tables ([`tables.md`](tables.md), LaTeX in [`tables.tex`](tables.tex))

| Table | Content |
|---|---|
| 1 | Dataset: pages, symbol boxes, pipe segments, text lines, connected symbol pairs of the 40 training and 25 test pages |
| 2 | Main results on the test pages: symbols, lines, text, edges, pairs; ours (3 seeds), Faster R-CNN, YOLO11x, best VLM |
| 3 | Symbol detection with three seeds of every method (test pooled and macro F1, training out of fold) |
| 4 | Ablation of the symbol detector (seed 0), test and training |
| 5 | Connectivity: ours, the symbols of Faster R-CNN and YOLO11x in the same pipeline, reference symbols, reference lines |
| 6 | The six open vision-language models on B1, B3, B4, B6, B7, B8, next to ours |
| 7 | Text with PP-OCRv5 (whole pages, and given the reference boxes) |

## Figures ([`figures/`](figures/))

| Figure | Content |
|---|---|
| `fig_tasks` | The four tasks: ours (mean and std of 3 seeds), Faster R-CNN, YOLO11x, best VLM |
| `fig_seeds` | Symbol F1 of every seed of the three detectors |
| `fig_ablation` | Change of the symbol F1 when one part is removed, test (seed 0) and training, with the seed spread shaded |
| `fig_connectivity` | Edge and pair F1 with the same pipeline, and with the reference symbols or lines (upper bounds) |
| `fig_vlm` | Heat map of the vision-language models and ours on the seven tests |
| `fig_per_page` | Pair F1 of every test page against its number of reference pairs |
| `fig_qual_symbols` | Four test windows: ours, Faster R-CNN, YOLO11x, Qwen3-VL (green matched, red extra, dashed orange missed) |
| `fig_qual_lines_graph` | Pipe lines (reference, ours, Qwen2.5-VL) and connectivity (reference, ours, InternVL3.5 given the reference boxes) |
| `fig_qual_text` | Text read by PP-OCRv5 and by Qwen3-VL on the whole page |

The windows of the qualitative figures are chosen by a fixed rule, not by hand: the window with the most reference objects
on the page; for symbols the window where ours differs most from the two detectors, in either direction (ECWS shows a
window where ours is worse, AC Power the hardest page).

## Main numbers (test pages)

| | Symbols F1 (pooled) | Lines F1 | Text read rate | Edge F1 | Pair F1 |
|---|---|---|---|---|---|
| Ours, 3 seeds | 0.884 +- 0.026 | 0.870 +- 0.001 | 0.873 | 0.739 +- 0.006 | 0.741 +- 0.012 |
| Ours, seed 0 | 0.909 | 0.871 | 0.873 | 0.741 | 0.753 |
| Faster R-CNN | 0.843 +- 0.005 | - | - | 0.731 | 0.720 |
| YOLO11x | 0.827 +- 0.014 | - | - | 0.701 | 0.695 |
| Best VLM | 0.105 | 0.076 | 0.394 | - | 0.262 (given the boxes) |

## Notes for the text of the paper

- Report the means and standard deviations of the three seeds. Seed 0 is the best of the three for the symbols
  (0.909 against 0.858 and 0.884); the mean is 0.884.
- Every choice was made on the 40 training pages out of fold (the 4 detector folds); the test pages were scored once per
  setting. Many components of the third version were added after earlier test scores had been seen; whether a component
  was used was decided on the training pages. One decision was made after the test scores: the ResNet50 re-scorer was not
  used (`../results/pipeline_v3/README.md`).
- The graph parameters were chosen on the training pages over about 140 settings, so the training scores carry a
  selection bias; the test pages were scored once.
- The baselines use the same 40 training pages, the same folds and the same way of choosing thresholds. In the
  connectivity comparison their symbols go through our pipeline, with their own thresholds and graph classifier chosen on
  the training pages.
- Each component is a single model; the 7 views and the left-right flip of the re-scorer are test-time transformations
  of one model. Earlier versions pooled the candidates of three detectors (a stacked ensemble); the official version uses
  one detector.
- The ablations are single runs (seed 0); differences smaller than the seed spread (about 0.026 on the test pages, 0.015
  on the training pages) are not reliable.
- The largest remaining errors are on test pages with drawing types that the training pages do not contain (the AC power
  single-line diagram, large hollow equipment boxes); the changes tried after the official version are listed in
  `../results/pipeline_v3/README.md`, none better on the training pages.
