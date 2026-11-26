"""Collect finished runs from one or more result roots into one table.

Score per run = mean success over the last three evaluations (0.8M / 0.9M / 1.0M steps by default).
Legacy runs from dual-goal-representations are mapped to this repo's option names
(adaptive_expectile=True -> tau_schedule='adaptile').

Usage:
  python scripts/collect.py exp/adaptile ~/projects/dual-goal-representations/exp/goal_representation [--csv out.csv]
"""

import argparse
import csv
import glob
import json
import os
import statistics as st

FINAL_STEPS = [800_000, 900_000, 1_000_000]


def describe(flags):
    """Return (agent, schedule, expectile, shuffle, lambda) in this repo's terms."""
    a = flags['agent']
    if 'tau_schedule' in a:
        schedule = a['tau_schedule']
    else:  # Legacy dual-goal-representations flags.
        schedule = 'adaptile' if a.get('adaptive_expectile') in (True, 'True') else 'fixed'
        if schedule == 'adaptile' and a.get('adaptive_expectile_mode', 'heuristic') != 'heuristic':
            schedule = 'legacy-' + a['adaptive_expectile_mode']
    return a['agent_name'], schedule, a['expectile'], bool(a.get('tau_shuffle', False)), float(a.get('dist_weight_lambda', 0.0))


def collect(roots):
    rows = []
    for root in roots:
        for flags_path in sorted(glob.glob(os.path.join(os.path.expanduser(root), '**', 'flags.json'), recursive=True)):
            run_dir = os.path.dirname(flags_path)
            flags = json.load(open(flags_path))
            eval_path = os.path.join(run_dir, 'eval.csv')
            evals = [r for r in csv.DictReader(open(eval_path))] if os.path.exists(eval_path) else []
            evals = [r for r in evals if r.get('evaluation/overall_success')]
            steps = [int(float(r['step'])) for r in evals]
            finished = steps[-3:] == FINAL_STEPS
            agent, schedule, expectile, shuffle, lam = describe(flags)
            rows.append(dict(
                env=flags['env_name'], agent=agent, schedule=schedule,
                expectile=expectile if schedule == 'fixed' else '', shuffle=shuffle, dist_weight_lambda=lam,
                seed=flags['seed'], group=os.path.basename(os.path.dirname(run_dir)), finished=finished,
                score=round(st.mean(float(r['evaluation/overall_success']) * 100 for r in evals[-3:]), 2) if finished else '',
                run_dir=run_dir,
            ))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('roots', nargs='+')
    parser.add_argument('--csv')
    args = parser.parse_args()
    rows = collect(args.roots)
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    done = [r for r in rows if r['finished']]
    print(f'{len(rows)} runs, {len(done)} finished')
    keyf = lambda r: (r['env'], r['agent'], r['schedule'], str(r['expectile']), r['shuffle'], r['dist_weight_lambda'])
    groups = {}
    for r in done:
        groups.setdefault(keyf(r), []).append(r['score'])
    for k in sorted(groups):
        v = groups[k]
        std = f'{st.stdev(v):5.1f}' if len(v) > 1 else '    -'
        print(f'{k[0]:<32} {k[1]:<11} {k[2]:<9} tau={k[3]:<5} shuffle={k[4]!s:<5} lam={k[5]:<4g} n={len(v):<2} {st.mean(v):5.1f} ±{std}')


if __name__ == '__main__':
    main()
