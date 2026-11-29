# Task 4: the whole pipeline on the 25 test pages

`<page>/` holds every intermediate output of the pipeline on one test page:

| File | Content |
|---|---|
| `text.json` | PP-OCRv5 text lines (task 3): `{"items": [{"id", "box", "text", "rot", "score"}]}` |
| `lines.json` | pipe segments, format of `lines/<page>.json`: horizontal and vertical segments extracted from the U-Net pipe probability (test pages: mean of the two fold models) |
| `symbols.json` | symbol boxes of the re-scorer (task 1): `[[x0, y0, x1, y1, score], ...]`; the index is the node id of the graph |
| `graph.json` | the graph of `topology_verified/code/topo.build` on these symbols and lines (filled-dot test at crossings, no manual edits), format of `topology_verified/<page>.json` (symbols, junctions, links with their paths, neighbors, crossings) |
| `graph_llm.json` | the graph for a language model: `{"nodes": [{"id", "category", "captions"}], "links": [[id1, id2], ...]}`; links are the connected symbol pairs (`neighbors`), the category is the class from the symbol classifier trained on the 40 training pages only, the captions are the text lines whose nearest symbol (box center to text box) is this one within 100 px, nearest first |

Command (from `experiments/code/`): `python pipeline.py --test-pages --out ../results/pipeline` (about 1 min for the 25
pages, plus the classifier). The same script runs every model on a new page image: `python pipeline.py --image page.png --out DIR`.

## Scores (`eval/score.py graph`, test pages)

| Symbols | Lines | Edge P | Edge R | Edge F1 | Sheet-exact | Symbol-pair F1 |
|---|---|---|---|---|---|---|
| pipeline (re-scorer) | pipeline (U-Net) | 0.516 | 0.533 | **0.519** | 0 of 25 | 0.535 |
| reference | pipeline (U-Net) | 0.628 | 0.616 | 0.607 | 0 of 25 | 0.654 |
| pipeline (re-scorer) | reference (`gt_lines/`) | 0.706 | 0.721 | 0.713 | 1 of 25 | 0.681 |
| reference | reference | 0.907 | 0.942 | 0.924 | 6 of 25 | 0.907 |

Lines alone (`eval/score.py lines`): P 0.801, R 0.692, F1 0.710. Symbols alone: F1 0.861 (task 1). Text: see task 3.

The lines are the weakest stage: only horizontal and vertical segments are extracted, and on three APR1400 test pages
drawn with very thin lines (`AFW_APR1400`, `CCWS_APR1400`, `ESW_APR1400`) the U-Net marks almost no pipe ink, so these
pages get 0 to 4 segments and nearly no links.
