"""HIQL kill test report (experiments/hiql_killtest.jobs).

Rule D, written 2026-11-27 before any result. For each task (antmaze-giant-navigate, antmaze-large-stitch),
gap = Adaptile - best of {HIQL default fixed 0.7, fixed 0.8}, on the seeds all three configs have.
  PASS if some task has gap >= 10 points and gap > the larger seed std,
  and no task has gap < -5 (Adaptile must not clearly hurt stitching).
Sanity check: HIQL default should be near the OGBench-reported numbers (giant 65, large-stitch 67);
a difference above 10 points is flagged, because then our HIQL baseline is suspect.

Usage: python experiments/hiql_killtest_report.py [results root, default exp/adaptile]
"""

import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from collect import collect  # noqa: E402

TASKS = {'antmaze-giant-navigate-v0': 65, 'antmaze-large-stitch-v0': 67}  # OGBench-reported HIQL success.
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'exp', 'adaptile')
rows = [r for r in collect([root]) if r['group'] == 'HIQLKillTest' and r['agent'] == 'hiql']


def config(r):
    return 'adaptile' if r['schedule'] == 'adaptile' else f"fixed {r['expectile']}"


scores = {}
for r in rows:
    if r['finished']:
        key = (r['env'], config(r))
        if r['seed'] in scores.setdefault(key, {}):
            raise SystemExit(f'duplicate finished run: {key} seed {r["seed"]}')
        scores[key][r['seed']] = r['score']
unfinished = [f"{r['env']} {config(r)} s{r['seed']}" for r in rows if not r['finished']]

configs = ['fixed 0.7', 'fixed 0.8', 'adaptile']
results, complete = {}, True
for task, reported in TASKS.items():
    print(task)
    for c in configs:
        v = scores.get((task, c), {})
        vals = [v[s] for s in sorted(v)]
        std = f'{st.stdev(vals):4.1f}' if len(vals) > 1 else '   -'
        mean = f'{st.mean(vals):5.1f}' if vals else '    -'
        print(f'  {c:<10} n={len(vals)}  {mean} ± {std}   ' + ', '.join(f'{x:.1f}' for x in vals))
    default = scores.get((task, 'fixed 0.7'), {})
    if default:
        m = st.mean(default.values())
        flag = 'OK' if abs(m - reported) <= 10 else 'CHECK BASELINE'
        print(f'  HIQL default vs OGBench-reported {reported}: {m - reported:+.1f}  {flag}')
    shared = set.intersection(*[set(scores.get((task, c), {})) for c in configs])
    complete &= len(shared) == 4
    if len(shared) < 2:
        print('  not enough shared seeds')
        continue
    seeds = sorted(shared)
    means = {c: st.mean(scores[task, c][s] for s in seeds) for c in configs}
    stds = {c: st.stdev([scores[task, c][s] for s in seeds]) for c in configs}
    best = max(['fixed 0.7', 'fixed 0.8'], key=lambda c: means[c])
    gap, noise = means['adaptile'] - means[best], max(stds['adaptile'], stds[best])
    results[task] = (gap, noise)
    print(f'  Adaptile - best fixed ({best}) = {gap:+.1f}, larger std {noise:.1f}, shared seeds {seeds}')

if results:
    win = any(g >= 10 and g > n for g, n in results.values())
    harm = any(g < -5 for g, _ in results.values())
    verdict = 'PASS' if win and not harm else 'FAIL'
    print(f"\nrule D: {verdict if complete and len(results) == 2 else 'provisional (' + verdict + ' so far)'}")
if unfinished:
    print(f'unfinished ({len(unfinished)}): ' + ', '.join(unfinished))
