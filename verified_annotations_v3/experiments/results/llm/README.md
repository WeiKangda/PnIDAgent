# Task 9: baselines with an open-weight vision-language model

Baselines B1, B3 and B4 of [`../../llm_baselines.md`](../../llm_baselines.md) with **Qwen3-VL-8B-Instruct**
(`Qwen/Qwen3-VL-8B-Instruct`, Hugging Face, downloaded 29 November 2026), run locally with transformers 4.57.1 in
bfloat16 on one RTX 3090, 29 November 2026. Code: [`../../code/vlm_baselines.py`](../../code/vlm_baselines.py);
`ocr_crops.py` for the PP-OCRv5 counterpart of B4.

Decoding: greedy (temperature 0). A response that does not parse as the requested JSON is retried twice (sampling at
temperature 0.3), then counted as an empty answer. Every request and raw response, with its token counts and time, is in
`<baseline>/<model>/<page>/<n>.json`. Test pages only; no test label is in a prompt. Spread: B4 was repeated three times on the first 5 test pages (`b4/<model>_repeat{1,2,3}/`); all 450 answers
were identical in the four runs (exact 0.854, CER 0.048 on these pages in every run), so the other settings were run once.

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

## Tokens and time

The model runs locally, so there is no API cost; the tokens (all tries, including retries) and the GPU time on one RTX 3090 instead:

| Run | Pages | Requests | Tokens in | Tokens out | GPU hours | Minutes per page |
|---|---|---|---|---|---|---|
| b4/Qwen3-VL-8B-Instruct | 25 | 144 | 228,848 | 77,152 | 0.91 | 2.2 |
| b3/Qwen3-VL-8B-Instruct | 25 | 25 | 661,922 | 452,222 | 8.22 | 19.7 |
| b3/Qwen3-VL-8B-Instruct_rep1.05 | 25 | 25 | 618,318 | 387,994 | 7.04 | 16.9 |
| b1_zero/Qwen3-VL-8B-Instruct | 25 | 189 | 548,286 | 69,490 | 0.87 | 2.1 |
| b1_legend/Qwen3-VL-8B-Instruct | 25 | 189 | 938,193 | 70,900 | 0.89 | 2.1 |
