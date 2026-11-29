#!/bin/bash
# Task 1, after the detectors and the pipe U-Nets are trained (run_jobs.sh chains): fold predictions -> the 7-view candidate
# pool -> pipe probability maps -> re-scorer data -> 5 re-scorer folds on 2 GPUs -> evaluation and the result files.
set -e
cd "$(dirname "$0")"
W=$(python3 -c "import cfg; print(cfg.WORK)")
TW() { echo "$W/runs/tile_$1/weights/last.pt"; }
BW() { ls "$W"/runs/big_$1/weights/last.pt "$W"/runs/detect/runs/big_$1/weights/last.pt 2>/dev/null | head -1; }
rm -f "$W"/selfsim_cache/tile4*.json "$W"/selfsim_cache/big4*.json "$W"/selfsim_cache/tile_B.json "$W"/selfsim_cache/big_B.json
# fold k model -> fold k training pages; the model on all training pages -> the test pages (no model predicts a page it was trained on)
( python3 tile_predict.py 0 tile4_F0 "$(TW F0)" F0 && python3 tile_predict.py 0 tile4_F2 "$(TW F2)" F2 && python3 tile_predict.py 0 tile_B "$(TW A)" B &&
  python3 big_predict.py 0 big4_F0 "$(BW F0)" F0 && python3 big_predict.py 0 big4_F2 "$(BW F2)" F2 && python3 big_predict.py 0 big_B "$(BW A)" B ) &
( python3 tile_predict.py 1 tile4_F1 "$(TW F1)" F1 && python3 tile_predict.py 1 tile4_F3 "$(TW F3)" F3 &&
  python3 big_predict.py 1 big4_F1 "$(BW F1)" F1 && python3 big_predict.py 1 big4_F3 "$(BW F3)" F3 && python3 pipe_seg.py predict 1 ) &
wait
python3 merge_cache.py tile4 tile4_F0 tile4_F1 tile4_F2 tile4_F3 tile_B
python3 merge_cache.py big4 big4_F0 big4_F1 big4_F2 big4_F3 big_B
python3 rel_prep.py && python3 rel_prep_pipe.py
export REL_STAGEEMB=1 REL_CVCROP=1 REL_DATA=rel_data_pipe REL_CASC=avg_first
TAG=v3_prt2cv_se
( python3 rel_model2.py fold 0 0 $TAG wpre stages=2 && python3 rel_model2.py fold 2 0 $TAG wpre stages=2 && python3 rel_model2.py fold 4 0 $TAG wpre stages=2 ) &
( python3 rel_model2.py fold 1 1 $TAG wpre stages=2 && python3 rel_model2.py fold 3 1 $TAG wpre stages=2 ) &
wait
python3 rel_model2.py eval $TAG
python3 export_detection.py $TAG
echo PHASE2_DONE
