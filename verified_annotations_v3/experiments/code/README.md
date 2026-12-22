# Code of the experiments

The pipeline of the paper (symbol detection with the relational re-scorer, pipe U-Net, PP-OCRv5 text, graph assembly)
and the scripts that produced every result in [`../results/`](../results/). No script contains an absolute path: the
paths are in `config.json` (copy [`config.example.json`](config.example.json); relative paths are relative to the config
file), read by [`cfg.py`](cfg.py). Set `PNID_CONFIG` to use another config file.

## Environment

- Python 3.9, PyTorch 2.5.1 with CUDA 12.1, torchvision, Ultralytics 8.4.51, OpenCV 4.13, NumPy 2.0, Pillow, scikit-learn
  (`pip install torch==2.5.1 torchvision ultralytics==8.4.51 opencv-python numpy pillow scikit-learn`).
- PP-OCRv5: PaddleOCR 3.7.0 with PaddlePaddle 3.2.0 (GPU) in a separate environment; give its Python as `ocr_python`.
- Run on 2 x RTX 3090 (24 GB). Every training job fits on one card.

## Weights

Release `v3-experiments` of this repository holds the models of the official third version (21 December 2026, see
[`../results/pipeline_v3/README.md`](../results/pipeline_v3/README.md)), with `SHA256SUMS`. Put each file at the place in
the right column (`WORK` is the `work` folder of `config.json`); `A` is the model on all 40 training pages (used for the
test pages and for new pages), `F0`..`F3` the models of the 4 detector folds (out-of-fold results of the training pages).

| Asset | What | Place |
|---|---|---|
| `yolo11x_{A,F0..F3}.pt` | YOLO11x (COCO-pretrained) on 640 px tiles of the training pages: the first stage (7 views) | `WORK/runs/baseline_yolo_{40,F<k>}/weights/last.pt` |
| `rescorer_v3_{A,F0..F3}.pt` | relational re-scorer on the 7-view candidates (tag `v3_yvsX`) | `WORK/rel_runs/v3_yvsX_fold{full,<k>}.pt` |
| `crop_encoder_pretrained.pt` | ResNet18 crop encoder pretrained on P&ID crops without labels (training only) | config `crop_encoder_weights` |
| `pipe_unet_v1_A.pt` | first-version pipe U-Net: the re-scorer's pipe tokens | `WORK/pipe_seg_v1A40/unet_A.pt` |
| `pipe_unet_cnxs_{A,F0..F3}.pt` | ConvNeXt-Small pipe U-Net with page position (`PIPE_COORD=1 PIPE_ENC=cnxs`) | `WORK/pipe_seg_cnxsT/unet_{A,-F<k>}.pt` |
| `junction_unet_cnxs_{A,F0..F3}.pt` | ConvNeXt-Small junction U-Net (`PIPE_JCT=1`, same inputs) | `WORK/pipe_seg_jctS/unet_{A,-F<k>}.pt` |
| `graph_classifier_v3.pkl` | graph classifier of the dangling edges (threshold 0.25, degree-2 merge) | `WORK/graph_clean/rescorer_yvsX_light_graph2_cnxsT_jctS_bt_c.pkl` |
| `symbol_classifier_convnext.pt` | ConvNeXt-Tiny symbol classifier on the training pages (classes, actuators) | config `classifier_weights` |

PP-OCRv5 downloads its own models. The weights of the first and second versions and of the other experiments listed
below were not uploaded (they are not needed for the official version); they can be shared on request.

| Earlier asset (not uploaded) | What | Config key / place |
|---|---|---|
| `soup5.pt` | base detector (YOLO11x weight average) | `soup5_weights` |
| `crop_encoder_pretrained.pt` | crop encoder pretrained without labels | `crop_encoder_weights` |
| `tile_{A,F0,F1,F2,F3}.pt` | tile detectors (all training pages, 4 folds) | `WORK/runs/tile_<k>/weights/last.pt` |
| `big_{A,F0,F1,F2,F3}.pt` | large-equipment detectors | `WORK/runs/detect/runs/big_<k>/weights/last.pt` |
| `unet_{A1,A2}.pt` | pipe U-Nets (2 folds) | `WORK/pipe_seg/` |
| `rescorer_fold{0..4}.pt`, `rescorer_eval.json` | relational re-scorers and their selection | `WORK/rel_runs/v3_prt2cv_se_fold<k>.pt`, `v3_prt2cv_se_eval.json` |
| `classifier_train_pages.pt` | symbol classifier on the training pages (node categories) | `classifier_weights` |
| `finetuned_{A,F0,F1,F2,F3}.pt` | base detector fine-tuned on the training pages (task 2) | `WORK/runs/ft_<k>/weights/last.pt` |
| `pipe_probability_maps.zip` | U-Net pipe probability of the 65 pages (task 1) | - |
| `unet_rot_{A1,A2}.pt` | second version: pipe U-Nets trained with rotated tiles (2 folds; out-of-fold maps of the training pages) | `WORK/pipe_seg_rot/unet_<k>.pt` |
| `unet_rot4_{A,F0,F1,F2,F3}.pt` | second version: the same on all 40 training pages (`A`, used for the test pages) and on the 4 folds of the detectors | `WORK/pipe_seg_rot4/unet_A.pt`, `unet_-F<k>.pt` |
| `rescorer_s{1..4}_fold{0..4}.pt`, `rescorer_v2_eval.json` | second version: the re-scorer trained with random seeds 1 to 4, and the selection of the 5-seed mean | `WORK/rel_runs/v3_prt2cv_se_s<s>_fold<k>.pt`, `v3_ens5_eval.json` |
| `pipe_probability_maps_v2.zip` | second version: probability of the rotated-tile U-Nets (training pages out of fold, 2 and 4 folds; test pages from model `A`) | - |

## Entry point

```
python pipeline.py --image page.png --out DIR --v3 [--gpu 0]
```

runs the official third version on one page image (weights above): PP-OCRv5 text; the light-line correction; the 7
views of YOLO11x re-scored by the relational re-scorer (graph symbols at score 0.01, symbol output at 0.03 in
`symbol_detection.json`); the ConvNeXt-Small pipe and junction U-Nets (maps written to `WORK/_image_maps/`), the pipe
segments of `lines2.py` (thresholds 40 / 48) with branch tracing; the graph of `topo.build` (tol 10, pad 10) with
`xcross.py`, the graph classifier and the degree-2 merge; classes from the symbol classifier. On the test pages it gives
the files of [`../results/pipeline_v3_yvsX2/`](../results/pipeline_v3_yvsX2/) (checked on two pages, one with light
lines: the same symbols, segments and links). About one minute per page on one RTX 3090.

The first version, without `--v3`:

```
python pipeline.py --image page.png --out DIR [--gpu 0]
```

runs every model on one page image and writes `DIR/<page>/text.json`, `lines.json`, `symbols.json`, `graph.json` and
`graph_llm.json` (formats in [`../results/pipeline/README.md`](../results/pipeline/README.md)): PP-OCRv5 text; U-Net pipe
probability (mean of the two fold models) and the horizontal and vertical pipe segments on it; candidates from the 7
views (base detector on the page, scaled by 1.25 and 0.8, flipped left-right and up-down; tile and large-equipment
detectors trained on all training pages), re-scored by the 5 fold re-scorers (mean, each with its left-right flip) and
selected with the selection chosen on the training pages; the graph of `topology_verified/code/topo.build`; node
categories from the classifier and captions from the text.

With `--v2` it runs the second version ([`../results/pipeline_v2/README.md`](../results/pipeline_v2/README.md)): the
5-seed re-scorer (config `rescorer_tags_v2`, `rescorer_selection_v2`), the pipe segments of `lines2.py` on the
rotated-tile U-Net trained on all training pages, and the X-crossing decisions of `xcross.py`.

## Commands of each result

| Result | Commands |
|---|---|
| Task 1 | see [`../results/symbol_detection/README.md`](../results/symbol_detection/README.md) (`big_data.py`, `tiles.py`, `folds4.py`, `train_tile.py`, `train_big.py`, `pipe_seg.py`, `phase2.sh`, `rel_model2.py`, `export_detection.py`) |
| Task 2 | `python finetune.py tiles`; `python finetune.py build <k> <k>` and `python finetune.py train <k> <gpu>` for k = A, F0..F3; `python finetune.py predict A <gpu> B`, `python finetune.py predict F<k> <gpu> F<k>`; `python export_finetune.py` |
| Task 3 | `python ocr5_pages.py 0 1 gpu:0` in the PaddleOCR environment (`raw/`); `text/` is its conversion (see [`../results/text_ocr/README.md`](../results/text_ocr/README.md)) |
| Task 4 | `python pipeline.py --test-pages --out ../results/pipeline` |
| Second version | U-Nets: `PIPE_TAG=_rot PIPE_ROTAUG=1 python pipe_seg.py train <A1\|A2> <gpu>` and `predict`; `PIPE_TAG=_rot4 PIPE_ROTAUG=1 PIPE_FOLDS=4 python pipe_seg.py train <-F0..-F3\|A> <gpu>` and `PIPE_TAG=_rot4 PIPE_FOLDS=4 python pipe_seg.py predict <gpu>`. Re-scorer seeds: `REL_SEED=<s> python rel_model2.py fold <k> <gpu> v3_prt2cv_se_s<s> wpre stages=2` (s = 1..4, k = 0..4, environment of task 1), `python export_detection_v2.py v3_ens5 v3_prt2cv_se v3_prt2cv_se_s1 v3_prt2cv_se_s2 v3_prt2cv_se_s3 v3_prt2cv_se_s4`. Test pages: `python pipeline.py --test-pages --v2 --out ../results/pipeline_v2`. Training pages: `python export_lines_v2.py WORK/pipe_seg_rot ../results/symbol_detection/oof_predictions_rescorer_v2.json ../results/pipeline_v2/train_oof/lines train` |
| Classifier for the node categories | `python ../../../symbol_classifier/build_cache.py --out CACHE`, `python train_classifier_train_pages.py --cache CACHE --save WORK/classifier_train_pages.pt` |
| Scores | `python ../eval/score.py ...` (see [`../eval/README.md`](../eval/README.md)) |

`run_jobs.sh <gpu> "<cmd>" ...` runs a list of commands on one GPU and logs their times to `WORK/logs/jobs.log`.

## Files

The detection code is the code of `verified_annotations/symbol_detection/code/` (branch `verified-annotations`) with
the paths moved to `cfg.py`, the labels and folds of this release, and the pipe layer `gt_lines/` (solid and dashed)
instead of the annotated lines. New here: `cfg.py`, `big_data.py` (the large-equipment data, rebuilt from its rule),
`finetune.py`, `export_detection.py`, `export_finetune.py`, `pipeline.py`, `train_classifier_train_pages.py`,
`run_jobs.sh`, `phase2.sh`, `phase2b.sh`. Second version: `lines2.py` (pipe segments), `lines_vec.py` (skeleton
tracing), `xcross.py` (X-crossing decisions), `export_detection_v2.py`, `export_lines_v2.py`, and the options
`PIPE_ROTAUG` / `PIPE_FOLDS` of `pipe_seg.py`.
