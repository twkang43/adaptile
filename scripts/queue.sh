#!/bin/bash
# Run a list of training jobs, PARALLEL at a time on one GPU, detached from the terminal.
#
# Usage (from the repo root):
#   setsid nohup bash scripts/queue.sh experiments/<name>.jobs > logs/<name>_queue.log 2>&1 < /dev/null &
#
# Job file: one job per line, "name|main.py arguments". Blank lines and lines starting with # are ignored.
# COMMON arguments for every job can be given on a line "COMMON|...".
#
# - Finished jobs (logs/<name>/<job>.done) are skipped, so re-running the same command resumes the queue.
# - Pause:  touch logs/<name>/STOP   (running jobs finish, no new ones start; delete the file and re-run to resume)
# - Kill:   kill -TERM -- -$(cat logs/<name>/queue.pgid)
# - SKIP_JOBS="job1 job2" skips jobs that another queue is already running.
set -u
JOBS_FILE=$(realpath "$1")
NAME=$(basename "$JOBS_FILE" .jobs)
cd "$(dirname "$0")/.."
source /home/user/anaconda3/etc/profile.d/conda.sh
conda activate dual

export LD_LIBRARY_PATH=""               # let jax find its pip-installed CUDA libs
export MUJOCO_GL=osmesa
export WANDB_MODE=${WANDB_MODE:-online}
export XLA_PYTHON_CLIENT_PREALLOCATE=false  # required to share one GPU across processes
export LOG_DIR="logs/$NAME"
export COMMON=$(grep '^COMMON|' "$JOBS_FILE" | head -1 | cut -d'|' -f2-)
PARALLEL=${PARALLEL:-4}

mkdir -p "$LOG_DIR"
ps -o pgid= -p $$ | tr -d ' ' > "$LOG_DIR/queue.pgid"
grep -v -E '^\s*(#|$)|^COMMON\|' "$JOBS_FILE" | xargs -P "$PARALLEL" -I{} bash -c '
  name="${1%%|*}"; args="${1#*|}"
  [ -e "$LOG_DIR/$name.done" ] && exit 0
  case " ${SKIP_JOBS:-} " in *" $name "*) echo "[skip]  $name (SKIP_JOBS)"; exit 0 ;; esac
  if [ -e "$LOG_DIR/STOP" ]; then echo "[skip]  $name (STOP file)"; exit 0; fi
  echo "[start] $name $(date "+%m-%d %H:%M")"
  python main.py $COMMON $args > "$LOG_DIR/$name.log" 2>&1
  code=$?
  [ "$code" -eq 0 ] && touch "$LOG_DIR/$name.done"
  echo "[done]  $name exit=$code $(date "+%m-%d %H:%M")"
' _ {}
echo "[queue finished] $(date "+%m-%d %H:%M")"
