# Task 3: PP-OCRv5 text of the 65 pages

- `raw/<page>.json`: the output of [`../../code/ocr5_pages.py`](../../code/ocr5_pages.py) (PP-OCRv5 server detection and
  recognition; each page read at 0, 90 cw and 90 ccw degrees, at native resolution with low thresholds and resized to
  2000 px; readings of the same place in several passes deduplicated by keeping the most credible one):
  `[{"poly", "box", "text", "score", "rot", "pass_rot", "pass"}]` in page pixels.
- `text/<page>.json`: the same readings in the format of `text/<page>.json` of the release, with a `score` per item:
  `{"name", "width", "height", "items": [{"id", "box", "text", "rot", "score"}]}`. Every reading is kept, whatever its
  score; the re-scorer of task 1 uses the readings with score >= 0.5.

The page images are identical to the ones this OCR was run on (pixel by pixel), so this is the output the re-scorer used.
PaddleOCR 3.7.0, PaddlePaddle 3.2.0.

Scores (`eval/score.py text`, 25 test pages, macro over pages):

| Readings | det P | det R | det F1 | exact | CER | direction | read rate |
|---|---|---|---|---|---|---|---|
| all | 0.485 | 0.845 | 0.584 | 0.923 | 0.026 | 0.963 | 0.873 |
| score >= 0.5 | 0.627 | 0.835 | 0.700 | 0.933 | 0.023 | 0.973 | 0.873 |
| score >= 0.8 | 0.748 | 0.821 | 0.777 | 0.947 | 0.012 | 0.982 | 0.867 |

All 65 pages, all readings: det F1 0.612, exact 0.880, CER 0.044, read rate 0.824.

Some readings are CJK characters: PP-OCRv5 reads dashes and small symbols as characters such as U+4E00 (914 characters
in all). They are the model's output and are kept as they are.
