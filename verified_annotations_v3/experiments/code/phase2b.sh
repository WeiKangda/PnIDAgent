#!/bin/bash
# Re-scorer part of phase2.sh: 5 folds on 2 GPUs, evaluation, result files.
cd "$(dirname "$0")"
export REL_STAGEEMB=1 REL_CVCROP=1 REL_DATA=rel_data_pipe REL_CASC=avg_first
TAG=v3_prt2cv_se
( bash run_jobs.sh 0 "python3 rel_model2.py fold 0 0 $TAG wpre stages=2" "python3 rel_model2.py fold 2 0 $TAG wpre stages=2" "python3 rel_model2.py fold 4 0 $TAG wpre stages=2" ) &
( bash run_jobs.sh 1 "python3 rel_model2.py fold 1 1 $TAG wpre stages=2" "python3 rel_model2.py fold 3 1 $TAG wpre stages=2" ) &
wait
python3 rel_model2.py eval $TAG && python3 export_detection.py $TAG && echo PHASE2B_DONE
