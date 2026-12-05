# Second version with the light-line correction (added after the test pages were scored)

**Status.** This correction is not part of the second version. It was added after the test pages had been scored, because
three APR1400 test pages got almost no pipe segments: `AFW_APR1400`, `CCWS_APR1400` and `ESW_APR1400`. The rule and
its numbers were set on the training pages. It is then applied automatically to every test page. It is reported apart
from [`../pipeline_v2/`](../pipeline_v2/README.md), which stays as it was.

## Cause

On these pages the pipes are thin, anti-aliased, light gray lines on white paper. The darkest gray along the annotated
pipes has a median of 221, 187 and 210. The pipeline takes only gray < 160 as ink: the U-Net output, its training loss
and the segment extraction are all limited to it. So only 2 to 4 % of the pipe pixels of these pages reach the
pipeline. One training page has the same drawing style in a milder form: `HVAC_APR1400_p3`, median 170, 49 % of its
pipe pixels under 160.

## Correction (`code/contrast.py`)

**Detection, from the image alone.** A page is a light-line page when:
- its paper is white (median gray >= 250), and
- its long horizontal and vertical lines (runs of at least 60 px at the 3300 px scale) are mostly light: their total
  length under gray 235 is at least 2.2 times their length under gray 160.

The threshold 2.2 was set on the training pages. It selects `HVAC_APR1400_p3` (ratio 2.49) and no other training page
(the highest is 1.98). Scanned pages have gray paper and are never selected.

**Darkening.** On a selected page, gray' = 255 - k (255 - gray). The factor k brings the median gray of the light line
pixels to 80. White stays white and black stays black.

**Where it is used.** The corrected image is used for the U-Net probability (`pipe_seg_rot4/unet_A.pt`), the pipe
segments (`lines2.py`) and the graph (`topo.build` and `xcross.py`). The symbols are the second version's, unchanged.

Command: `python pipeline.py --test-pages --v2 --light --out ../results/pipeline_v2_light`. Scoring:
`score.py lines --pred ../results/pipeline_v2_light` and `score.py graph ... --xcross --light`.

## Training pages (out of fold)

Only `HVAC_APR1400_p3` is selected (k = 2.06). Its out-of-fold U-Net is the rotated-tile model A1, and the symbols are
`oof_predictions_rescorer_v2.json`. Files are in `train_oof/`.

| `HVAC_APR1400_p3` | Second version | With the correction |
|---|---|---|
| Line P / R / F1 | 0.646 / 0.670 / 0.658 | 0.587 / 0.961 / 0.729 |
| Graph edge F1 / pair F1 (pipeline symbols) | 0.284 / 0.165 | 0.341 / 0.245 |

All 40 training pages: line F1 0.815 -> 0.816, edge F1 0.608 -> 0.609, pair F1 0.622 -> 0.624. No other page changes.

## Test pages (25)

The rule selects four test pages: the three above (k = 3.43, 2.06, 3.43) and `Power conversion system (NuScale)`
(k = 1.99). The other 21 pages are unchanged. `scores/` holds every `score.py` output.

| | Second version | With the correction |
|---|---|---|
| Lines P / R / F1 | 0.774 / 0.763 / 0.737 | 0.837 / 0.872 / **0.842** |
| Graph, pipeline symbols and lines: edge F1 / pair F1 | 0.570 / 0.612 | **0.620** / **0.646** |
| Graph, reference symbols, pipeline lines: edge F1 / pair F1 | 0.671 / 0.748 | 0.775 / 0.857 |
| Graph, pipeline symbols, reference lines: edge F1 / pair F1 | 0.738 / 0.729 | 0.737 / 0.730 |
| Graph, reference symbols and lines: edge F1 / pair F1 / sheet-exact | 0.951 / 0.960 / 10 | 0.951 / 0.961 / 10 |

| Page | Line F1 | Segments | Edge F1, pipeline symbols | Edge F1, reference symbols |
|---|---|---|---|---|
| AFW_APR1400 | 0.000 -> 0.961 | 1 -> 159 | 0.000 -> 0.589 | 0.000 -> 0.952 |
| CCWS_APR1400 | 0.007 -> 0.901 | 1 -> 281 | 0.000 -> 0.431 | 0.000 -> 0.831 |
| ESW_APR1400 | 0.000 -> 0.771 | 6 -> 125 | 0.000 -> 0.157 | 0.000 -> 0.735 |
| Power conversion system (NuScale) | 0.773 -> 0.785 | 188 -> 180 | 0.424 -> 0.500 | 0.566 -> 0.646 |

On the NuScale page the edge F1 rises while the pair F1 falls slightly (0.755 -> 0.733). The end-to-end graph of the
three APR1400 pages stays below the graph on the reference symbols. The cause is their symbol detection (F1 0.819,
0.598 and 0.413), which still runs on the uncorrected images.
