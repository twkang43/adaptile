#!/bin/bash
# Check that --num_seeds=2 reproduces two single-seed runs (same batches, same logged metrics).
# Runs on CPU in about a minute. Usage: bash tests/check_multi_seed.sh [agent: gcivl_dual|hiql]
set -u
AGENT=${1:-gcivl_dual}
OUT=$(mktemp -d)
cd "$(dirname "$0")/.."
source /home/user/anaconda3/etc/profile.d/conda.sh
conda activate dual
export JAX_PLATFORMS=cpu WANDB_MODE=offline MUJOCO_GL=osmesa LD_LIBRARY_PATH=""
case "$AGENT" in
  gcivl_dual) ARGS="--env_name=antmaze-large-navigate-v0 --agent=agents/gcivl_dual.py --agent.rep_expectile=0.9" ;;
  hiql) ARGS="--env_name=antmaze-large-navigate-v0 --agent=agents/hiql.py" ;;
esac
C="$ARGS --agent.tau_schedule=adaptile --train_steps=30 --log_interval=10 --eval_start=30 --eval_interval=30 --eval_episodes=1 --eval_tasks=1 --video_episodes=0 --save_dir=$OUT"
python main.py $C --run_group=Multi --seed=0 --num_seeds=2 > "$OUT/multi.log" 2>&1 &
python main.py $C --run_group=Single --seed=0 > "$OUT/s0.log" 2>&1 &
python main.py $C --run_group=Single --seed=1 > "$OUT/s1.log" 2>&1 &
wait
python - "$OUT" <<'EOF'
import csv, glob, json, os, sys
runs = {(os.path.dirname(f).split('/')[-2], json.load(open(f))['seed']): os.path.dirname(f)
        for f in glob.glob(os.path.join(sys.argv[1], 'adaptile', '*', '*', 'flags.json'))}
ok = len(runs) == 4
for seed in (0, 1):
    tm, ts = [list(csv.DictReader(open(runs[(g, seed)] + '/train.csv'))) for g in ('Multi', 'Single')]
    keys = [k for k in tm[0] if k.startswith(('training/', 'validation/')) and k in ts[0]]
    worst = max(abs(float(a[k]) - float(b[k])) / (abs(float(b[k])) + 1e-6) for a, b in zip(tm, ts) for k in keys)
    ok &= worst < 1e-3
    print(f'seed {seed}: {len(keys)} metrics x {len(tm)} rows, max relative difference multi vs single = {worst:.1e}')
print('PASS' if ok else 'FAIL')
EOF
rm -rf "$OUT"
