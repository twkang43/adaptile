# Experiments

One `*.jobs` file per experiment, run with `scripts/queue.sh` (see the top-level README).
Each line is `name|main.py arguments`; an optional `COMMON|...` line is added to every job.

Experiments run before this repo existed (kill tests, gate-2 sweep with the TRL control) live in
`~/projects/dual-goal-representations` (`killtest.sh`, `killtest2.sh`, `sweep.sh` and their `*_report.py` files on
branch `adaptile-legacy`). Their code path is checked to be equivalent by `tests/check_equivalence.py`.
