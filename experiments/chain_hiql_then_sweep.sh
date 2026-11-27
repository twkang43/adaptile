#!/bin/bash
# 2026-11-27: run the HIQL kill test first, then resume the legacy gate-2 sweep with rule-B tasks first.
#
# Launch (from the repo root):
#   setsid nohup bash experiments/chain_hiql_then_sweep.sh > logs/chain.log 2>&1 < /dev/null &
# The legacy sweep was paused with logs/sweep/STOP in the legacy repo; its running jobs finish on their own.
# Stop everything this chain started: kill -TERM -- -$(cat logs/hiql_killtest/queue.pgid)
set -u
NEW=/home/user/projects/adaptile
OLD=/home/user/projects/dual-goal-representations

cd "$NEW"
echo "[chain] HIQL kill test started $(date '+%m-%d %H:%M')"
bash scripts/queue.sh experiments/hiql_killtest.jobs > logs/hiql_killtest_queue.log 2>&1
echo "[chain] HIQL kill test finished $(date '+%m-%d %H:%M')"

# Wait until the paused legacy sweep manager has exited (it waits for its running jobs).
while pgrep -f "[b]ash sweep.sh" > /dev/null; do sleep 60; done

cd "$OLD"
rm -f logs/sweep/STOP
echo "[chain] legacy sweep resumed (reordered) $(date '+%m-%d %H:%M')"
bash sweep_reordered.sh > logs/sweep_queue3.log 2>&1
echo "[chain] legacy sweep finished $(date '+%m-%d %H:%M')"
