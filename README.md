# Adaptile

Adaptive expectile scheduling for offline goal-conditioned RL. IQL/IVL-style value learning uses one fixed
expectile τ for every state-goal pair. Adaptile instead sets τ per sample from the temporal distance implied by the
target value: far pairs get a lower τ (less optimism where the value signal is weak), near pairs a higher one.

The code is the OGBench reference implementation with Adaptile added as one module that GCIVL, HIQL, GCIQL and
GCIVL + Dual goal representations call from their value loss.

## Provenance

| Part | Source |
|---|---|
| Everything except the items below | [seohongpark/ogbench](https://github.com/seohongpark/ogbench) `impls/` at commit `6eda274` (first commit of this repo, unmodified, MIT) |
| `utils/expectile.py` | Adaptile (this project) |
| `agents/gcivl_dual.py`, `utils/dual.py`, extra options in `utils/networks.py` | [deepindermann/dual-goal-representations](https://github.com/deepindermann/dual-goal-representations) (MIT, see `third_party/`) |
| `--eval_start`, PID run names, `WANDB_MODE` in `main.py` / `utils/log_utils.py` | this project |

`git diff f572bc0` shows every change relative to upstream.

## Layout

```
agents/            gcbc, gcivl, gciql, qrl, crl, hiql, sac (upstream) + gcivl_dual (Dual port)
utils/expectile.py Adaptile schedule and its two controls
scripts/queue.sh   detached multi-run queue for one GPU (resumable, pausable)
scripts/collect.py per-run scores from one or more result roots (also reads legacy runs)
tests/             equivalence checks against upstream OGBench and the legacy Dual code
experiments/       job files (*.jobs), one per experiment
```

## Setup

```bash
conda activate dual              # jax 0.6.2 + cuda12 plugin, flax, ogbench
export LD_LIBRARY_PATH=""        # otherwise jax does not find its pip-installed CUDA libraries
```

## Options (any agent with an IVL/IQL value: gcivl, gcivl_dual, hiql, gciql)

| Flag | Default | Meaning |
|---|---|---|
| `--agent.tau_schedule` | `fixed` | `fixed` uses `--agent.expectile`; `adaptile` sets τ ∈ [0.5, 0.9] per sample |
| `--agent.tau_shuffle` | `False` | control: permute the Adaptile τ values within the batch (same distribution, no link to distance) |
| `--agent.dist_weight_lambda` | `0` | control from TRL (Park et al., ICLR 2026): weight each sample's loss by (1 + d)^(-λ) |

Current Adaptile rule (batch statistics of the distance d): d ≤ batch mean maps linearly from 0.9 (batch min) to 0.7
(mean); d > mean maps linearly from 0.7 to 0.5 (batch max). For GCIQL, d is read from the target critic.

## Running

Dual + GCIVL hyperparameters used so far (`--agent=agents/gcivl_dual.py --agent.alpha=10.0 --agent.rep_type=bilinear`):

| Environment | `rep_expectile` | `goalrep_dim` | `discount` |
|---|---|---|---|
| pointmaze-*-navigate | 0.9 | 64 | 0.99 |
| antmaze-medium/large-navigate, antsoccer | 0.9 | 256 | 0.99 |
| antmaze-giant, humanoidmaze-* | 0.9 | 256 | 0.995 |
| cube, scene, puzzle (play) | 0.7 | 256 | 0.99 |

Upstream baselines (HIQL, GCIQL, ...) use the per-environment settings in `hyperparameters.sh`.

Scoring follows OGBench: mean success over the evaluations at 0.8M, 0.9M and 1.0M steps, 50 episodes per goal.
Add `--eval_start=800000 --video_episodes=0` to skip the other evaluations.

Queue (one job per line, `name|main.py args`, optional `COMMON|args`):

```bash
setsid nohup bash scripts/queue.sh experiments/<name>.jobs > logs/<name>_queue.log 2>&1 < /dev/null &
touch logs/<name>/STOP                          # pause after running jobs finish; delete and re-run to resume
kill -TERM -- -$(cat logs/<name>/queue.pgid)    # stop now
```

Use `setsid nohup`: jobs started from an interactive tool session die when the session ends.

Multi-seed mode: `--num_seeds=K` trains seeds `seed, ..., seed+K-1` in one process with the update vmapped over seeds.
Each seed still gets its own run directory, wandb run and numpy RNG stream, so the results are the single-seed runs
(on CPU the logged metrics are bit-identical; `bash tests/check_multi_seed.sh [gcivl_dual|hiql]`).
Throughput on the RTX PRO 5000 with other jobs running (2026-11-27): one process with 4 seeds did 65.8 seed-steps/s
against 29.4 for a single-seed process (2.2x). The GPU saturates at about 4 processes, so use `--num_seeds` rather
than more parallel jobs. Evaluation runs seed by seed on the CPU.

Results:

```bash
python scripts/collect.py exp/adaptile ~/projects/dual-goal-representations/exp/goal_representation
```

## Verification

```bash
JAX_PLATFORMS=cpu python tests/check_equivalence.py --legacy ~/projects/dual-goal-representations
```

Result on 2026-11-26: all checks pass.

- With default options, gcivl / hiql / gciql produce bit-identical parameter updates to upstream OGBench.
- `gcivl_dual` matches the legacy code that produced the results below:
  - initialization and antmaze-large dataset batches are identical;
  - Adaptile and shuffled-τ updates are bit-identical.
- Fixed-τ updates differ only in how `1 − τ` is rounded: upstream style with a python float here, a float32 array in
  the legacy code. They become bit-identical when τ is passed as a float32 array.

## Results so far (legacy runs, GCIVL + Dual, antmaze-large-navigate)

Legacy runs live in `~/projects/dual-goal-representations/exp/goal_representation/{KillTest,KillTest2,Sweep}`
(branch `adaptile-legacy` of that repo).

| Setting | Seeds | Success (mean ± seed std) |
|---|---|---|
| Adaptile | 8 | 57.9 ± 7.0 |
| shuffled τ | 8 | 44.4 (gap +13.5, permutation p = 0.006) |
| fixed τ 0.5 / 0.6 / 0.7 / 0.8 / 0.85 / 0.9 | 4–8 | 45.1 / 42.9 / 41.7 / 43.8 / 37.8 / 25.4 |

Decision rules, each written before its results:

| Rule | Comparison | Status (2026-11-26) |
|---|---|---|
| Kill test | beat the best fixed τ by ≥ 10 points and more than the seed std | passed |
| A | beat shuffled τ | passed |
| B | no per-task tuning: within 5 points of each task's best fixed τ on ≥ 4/5 tasks, and ≥ 5 points above the best single fixed τ | running (`Sweep`) |
| C | beat the TRL-style re-weighting control (λ ∈ {0.5, 1, 2}) | queued (`Sweep`) |

Open issue: the Adaptile τ depends on the value it trains (a feedback loop), so the distance could instead come from a
separately trained estimator, such as the Dual representation value.
