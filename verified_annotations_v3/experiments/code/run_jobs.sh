#!/bin/bash
# Run a chain of jobs on one GPU, one after another, logging the start, end and duration of each to WORK/logs/jobs.log.
#   bash run_jobs.sh <gpu> "<job 1>" "<job 2>" ...     (each job is a command run in this folder; GPU is passed as $GPU)
cd "$(dirname "$0")"
GPU=$1; shift
WORK=$(python3 -c "import cfg; print(cfg.WORK)"); mkdir -p "$WORK/logs"
for job in "$@"; do
  name=$(echo "$job" | md5sum | cut -c1-8)_$(echo "$job" | tr ' /$' '___' | rev | cut -c1-60 | rev)   # unique per command
  t0=$(date +%s); echo "$(date '+%m-%d %H:%M:%S') START gpu$GPU $job" >> "$WORK/logs/jobs.log"
  GPU=$GPU bash -c "$job" > "$WORK/logs/$name.log" 2>&1; rc=$?
  echo "$(date '+%m-%d %H:%M:%S') END   gpu$GPU rc=$rc $(( ($(date +%s) - t0) / 60 )) min  $job" >> "$WORK/logs/jobs.log"
  [ $rc -ne 0 ] && echo "$(date '+%m-%d %H:%M:%S') FAILED, chain stopped: $job" >> "$WORK/logs/jobs.log" && exit $rc
done
echo "$(date '+%m-%d %H:%M:%S') CHAIN DONE gpu$GPU" >> "$WORK/logs/jobs.log"
