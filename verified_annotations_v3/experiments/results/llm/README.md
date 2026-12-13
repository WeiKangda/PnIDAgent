# Task 9: baselines with an open-weight vision-language model

Baselines B1, B3 and B4 of [`../../llm_baselines.md`](../../llm_baselines.md) with **Qwen3-VL-8B-Instruct**
(`Qwen/Qwen3-VL-8B-Instruct`, Hugging Face, downloaded 29 November 2026), run locally with transformers 4.57.1 in
bfloat16 on one RTX 3090, 29 November 2026. Code: [`../../code/vlm_baselines.py`](../../code/vlm_baselines.py);
`ocr_crops.py` for the PP-OCRv5 counterpart of B4.

Decoding: greedy (temperature 0). A response that does not parse as the requested JSON is retried twice (sampling at
temperature 0.3), then counted as an empty answer. Every request and raw response, with its token counts and time, is in
`<baseline>/<model>/<page>/<n>.json`. Test pages only; no test label is in a prompt. Spread: B4 was repeated three times on the first 5 test pages (`b4/<model>_repeat{1,2,3}/`); all 450 answers
were identical in the four runs (exact 0.854, CER 0.048 on these pages in every run), so the other settings were run once.

## More open-weight models (1 to 3 December 2026)

The same prompts, images and scoring with four more models from Hugging Face. They run on 2 x RTX 3090 with transformers
4.57.1 in bfloat16 (`vlm_baselines.py --model <id>`).

| Model | Hugging Face id | Notes |
|---|---|---|
| Qwen2.5-VL-7B | `Qwen/Qwen2.5-VL-7B-Instruct` | |
| InternVL3.5-8B | `OpenGVLab/InternVL3_5-8B-HF` | dynamic tiling: up to 2 tiles of 448 px per image for the crops of B4 / B1, 12 for the pages of B3 |
| Llama-3.2-11B-Vision | `unsloth/Llama-3.2-11B-Vision-Instruct` (Meta's weights, ungated copy) | spread over both GPUs; images encoded 4 at a time (identical output, checked); a model built for one image per prompt |
| LLaVA-OneVision-7B | `llava-hf/llava-onevision-qwen2-7b-ov-hf` | |
| Gemma-3-12B | `unsloth/gemma-3-12b-it` (Google's weights, ungated copy) | spread over both GPUs; run with PyTorch 2.8 (transformers 4.57.1 needs PyTorch >= 2.6 for its image attention masks), the others with PyTorch 2.4 |

Three rules were added to `vlm_baselines.py` for these runs. They hold for every model, and none of them changes a
saved Qwen3-VL-8B result:
- A generation stops when the answer repeats a block (4 times, at least 200 tokens) or when its last 50 number pairs
  count upwards ([k,k+1],[k+1,k+2],...). Such a stopped try counts as unparsed, as it would at the token limit.
- The parser also accepts a bare JSON list and an object that only lacks its closing brackets.
- On the saved answers, the stop rules fire on no answer that parsed, except one Qwen2.5-VL B3 page (Compressed Air
  system: 962 counting pairs that happened to close). That page is run again under the rule.

Results (test pages; B4 and B3 scored with `eval/score.py`, B1 with `vlm_baselines.py score b1`):

| Model | B4 exact | B4 CER | B4 direction | B1 class (zero / legend) | B1 actuator (zero / legend) | B3 pair P / R / F1 | B3 pages parsed | GPU hours |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B | 0.857 | 0.072 | 0.687 | 0.277 / 0.267 | 0.420 / 0.452 | 0.215 / 0.101 / 0.136 | 7 / 25 | 11.8 |
| Qwen2.5-VL-7B | 0.751 | 0.210 | 0.620 | 0.114 / 0.077 | 0.016 / 0.006 | 0.373 / 0.087 / 0.131 | 22 / 25 | 1.9 |
| InternVL3.5-8B | 0.421 | 0.464 | 0.631 | 0.128 / 0.084 | 0.498 / 0.573 | 0.466 / 0.191 / 0.262 | 20 / 25 | 6.2 |
| Gemma-3-12B | 0.530 | 0.363 | 0.595 | 0.165 / 0.074 | 0.424 / 0.166 | 0.233 / 0.137 / 0.164 | 15 / 25 | 11.4 |
| LLaVA-OneVision-7B | 0.070 | 0.927 | 0.414 | 0.003 / 0.008 | 0.101 / 0.137 | 0.029 / 0.008 / 0.013 | 7 / 25 | 5.5 |
| Llama-3.2-11B-Vision | 0.062 | 0.892 | 0.471 | 0.002 / 0.011 | 0.005 / 0.016 | 0.073 / 0.031 / 0.042 | 12 / 25 | 36.3 |

Notes:
- Qwen2.5-VL often answers names outside the given lists, e.g. VALV_GLOBE (339 times) and M instead of MOTOR (347
  times); these count as wrong, as for every model.
- On 18 of the 144 B4 requests, InternVL3.5 starts to reason in prose and does not reach the JSON within 1,536 tokens.
- Llama-3.2-Vision mixes up the 20 crops of a request: it invents sequences such as "ESW PUMP 1A, 2A, ...". In B3 it
  fills its answers with counting pairs; 12 of 25 pages parse, 6 of them only counting chains.
- In B1 Llama-3.2-Vision mostly describes the images instead of answering: 59 of 189 requests parse and 179 of 1,768 boxes are answered (zero-shot), 92 and 370 with the legend sheet.
- The token counts of Llama-3.2-Vision cover the text only: its images enter through cross-attention.
- LLaVA-OneVision answers B1 mostly with names outside the class list (V, Z, VALVE_gate) and often gives a B4 text to the wrong crop of its request.
- Gemma-3 reads none of the vertical lines in the right direction (direction 0.000 on vertical lines), and in B1 it answers "n/a" for the normal position of 1,728 of 1,738 boxes (open / closed accuracy 0.000).

## B4: text recognition (2,626 annotated text lines of the test pages; the `###` lines left out)

Input: the crop of each annotated line (3 px margin, not turned upright), 20 per request. Scored with
`eval/score.py text` with the annotated boxes as the predicted boxes (the model answered 2,624 of the 2,626 lines). Folder `b4/<model>/pred/`.

| Model | exact | CER | reading direction | exact, horizontal | exact, vertical | direction, vertical |
|---|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct | 0.857 | 0.072 | 0.687 | 0.899 | 0.767 | 0.178 |
| PP-OCRv5 on the same crops (`ocr_crops.py`) | 0.914 | 0.035 | 0.940 | 0.911 | 0.917 | 0.958 |

The model reads most vertical lines but answers rotation `0` for them. Its answers `90 cw` / `90cw` / `90 ccw` were mapped
to `cw` / `ccw`; a bare `90` (20 lines) is left as it is and counts as wrong.

## B3: connections between numbered symbols (the 25 test pages)

Input: the page with every annotated symbol box drawn and numbered in red, whole (1,600 px) and in 6 tiles (3 x 2 or
2 x 3, 15% overlap, at most 1,280 px each) in one request; the crossing convention and the dashed-line rule in the
prompt; compact JSON asked for. Scored with `eval/score.py pairs` (ids are the reference symbol ids).

| Model | Pair P | Pair R | Pair F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct (protocol) | 0.215 | 0.101 | 0.136 | 164 | 103 | 3840 |
| same responses, pairs taken from the unparsed text | 0.643 | 0.184 | 0.268 | 407 | 258 | 3597 |
| Qwen3-VL-8B-Instruct, repetition penalty 1.05 (protocol) | 0.281 | 0.130 | 0.172 | 212 | 201 | 3792 |

On 18 of the 25 pages the greedy answer falls into a loop that repeats a few pairs until the 8,192-token limit, so the
JSON never closes and the page counts as empty (14 of 25 pages with a repetition penalty of 1.05, folder `b3/Qwen3-VL-8B-Instruct_rep1.05/`); the second row reads the pairs out of these unfinished answers (not the
protocol; for information). For comparison, the assembler on the annotated symbols and lines gives a symbol-pair F1 of
0.907 (`eval/score.py graph --symbols gt --lines gt`) and on the annotated symbols with the pipeline's lines 0.654.

## B1: class, actuator and normal position of the annotated boxes (1,768 boxes of the test pages)

Input: for each box a close crop (8% margin, box in red) and a wider crop (three box sizes), 10 boxes per request; the
63 classes with their definitions, the actuator values and the normal-position rule in the prompt. Setting (b) adds a
legend sheet: one reference drawing per class from `symbol_classes/class_reference/`, named, as one image.

| Setting | Class accuracy | Class macro-F1 (classes with >= 5 boxes) | Actuator accuracy | Class and actuator | Fault-tree type accuracy | Open / closed accuracy |
|---|---|---|---|---|---|---|
| (a) zero-shot | 0.277 | 0.153 | 0.420 | 0.139 | 0.210 | 0.178 |
| (b) legend sheet | 0.267 | 0.157 | 0.452 | 0.124 | 0.203 | 0.212 |

A first run of (b) put the legend sheet before the symbol crops; the model then listed the classes of the sheet in their
order instead of classifying the symbols (class accuracy 0.055). It is kept in `b1_legend_sheet_first/` and was redone
with the sheet as the last image, named as a legend in the prompt (the row above; 1,766 of the 1,768 boxes answered).

The legend sheet does not raise the class accuracy of this model (0.267 against 0.277). For comparison, the symbol classifier of `symbol_classifier/` reaches 71.8% class accuracy on a document family it has not seen and 84.4% on new pages of known families (its README; cross-validated on all 65 pages, not this split).

## B6, B7, B8: symbols, pipe lines and text from the whole page (8 to 12 December 2026)

Input: each test page cut into 640 px tiles (10% overlap, about 30 per page; blank tiles skipped), one request per tile
with the grounding prompt of Qwen-VL for the task (`vlm_baselines.py b6|b7|b8`): B6 every symbol as a box, B7 every
straight pipe segment as a box (a box wider than tall becomes a horizontal segment through its middle, else a vertical
one), B8 every text line as a box with its reading. Qwen2.5-VL answers in pixels of the tile (resized to multiples of
28), the other models on a 0-1000 scale of the tile, stated in the prompt. One answer per tile: the first, greedy one
(`VLM_TRIES=1`; with up to three tries per tile the six models would have needed about a week; the tiles first run with
three tries were re-read with their first answer only). A box is read from `bbox_2d`, `bbox` or `box`, a plain
`[x1, y1, x2, y2]`, or an object with `x1 / y1 / x2 / y2` or `x / y / width / height`; a box of the whole tile is
dropped; B6 boxes of overlapping tiles are merged at IoU 0.5. Scored with `eval/score.py symbols / lines / text`, as the
pipeline. Folders `b6/<model>/`, `b7/<model>/`, `b8/<model>/` (`pred.json`, `pages/`, `score.json`, one answer file
per tile).

| Model | Tiles with a box: B6 / B7 / B8 | B6 symbols: pooled F1 (P / R) | B6 macro F1 | B7 lines: P / R / F1 (pooled F1) | B8 text: det P / R | B8 read rate (pooled) |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | 401 / 683 / 600 of 771 | 0.075 (0.081 / 0.069) | 0.096 | 0.107 / 0.073 / 0.076 (0.075) | 0.112 / 0.165 | 0.222 (0.156) |
| Qwen3-VL-8B | 332 / 352 / 668 of 772 | 0.105 (0.106 / 0.103) | 0.122 | 0.074 / 0.106 / 0.071 (0.070) | 0.165 / 0.312 | 0.394 (0.281) |
| InternVL3.5-8B | 5 / 98 / 377 of 772 | 0.000 (0.000 / 0.000) | 0.000 | 0.020 / 0.011 / 0.011 (0.015) | 0.006 / 0.009 | 0.011 (0.012) |
| Gemma-3-12B | 730 / 659 / 662 of 772 | 0.003 (0.002 / 0.010) | 0.003 | 0.021 / 0.080 / 0.032 (0.035) | 0.000 / 0.001 | 0.001 (0.002) |
| LLaVA-OneVision-7B | 287 / 480 / 50 of 772 | 0.003 (0.003 / 0.004) | 0.002 | 0.027 / 0.089 / 0.038 (0.043) | 0.000 / 0.000 | 0.001 (0.001) |
| Llama-3.2-11B-Vision | 2 / 301 / 241 of 772 | 0.000 (0.000 / 0.000) | 0.000 | 0.018 / 0.013 / 0.008 (0.014) | 0.000 / 0.000 | 0.005 (0.005) |
| The pipeline (third version; PP-OCRv5 for text) | - | 0.880 (0.957 / 0.815) | 0.906 | 0.847 / 0.868 / 0.846 (0.829) | 0.485 / 0.845 | 0.873 (0.856) |

Notes:
- Many boxes are not looked up on the drawing but written out as templates: InternVL3.5 gives boxes such as
  [100, 100, 150, 150], [200, 200, 250, 250] or describes the drawing in prose; Gemma-3 drew 8,398 symbol boxes, all on
  multiples of 50 and mostly 50 x 50 (17 match); LLaVA-OneVision lists evenly spaced lines; Llama-3.2-Vision answers
  almost every symbol request in prose (2 tiles with boxes).
- Gemma-3 reads many text lines (e.g. "GEN. CIRCUIT BRK.") but its boxes do not match the lines (its coordinates are on
  the requested 0-1000 scale: 99th percentile 989).
- The box keys `x1 / y1 / x2 / y2` and `x / y / width / height` were added to the parser after the first LLaVA-OneVision
  run (its B7 answers had scored 0); all models were then re-read with the same parser.

## Tokens and time

The model runs locally, so there is no API cost; the tokens (all tries, including retries) and the GPU time on one RTX 3090 instead:

| Run | Pages | Requests | Tokens in | Tokens out | GPU hours | Minutes per page |
|---|---|---|---|---|---|---|
| b4/Qwen3-VL-8B-Instruct | 25 | 144 | 228,848 | 77,152 | 0.91 | 2.2 |
| b3/Qwen3-VL-8B-Instruct | 25 | 25 | 661,922 | 452,222 | 8.22 | 19.7 |
| b3/Qwen3-VL-8B-Instruct_rep1.05 | 25 | 25 | 618,318 | 387,994 | 7.04 | 16.9 |
| b1_zero/Qwen3-VL-8B-Instruct | 25 | 189 | 548,286 | 69,490 | 0.87 | 2.1 |
| b1_legend/Qwen3-VL-8B-Instruct | 25 | 189 | 938,193 | 70,900 | 0.89 | 2.1 |
