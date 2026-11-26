"""Check that the Adaptile changes do not alter the original algorithms.

1. Upstream: with default options, gcivl / hiql / gciql give bit-identical parameter updates to the unmodified
   OGBench agents (taken from this repo's first commit). The Adaptile options must change the updates.
2. Legacy (optional, --legacy PATH): gcivl_dual matches agents/gcivl/state/dual.py of dual-goal-representations, the
   code that produced the kill-test results. Adaptile and shuffled-tau settings must be bit-identical; fixed-tau
   settings must become bit-identical once tau is passed as a float32 array (the only intended difference).

Usage (CPU is enough):  JAX_PLATFORMS=cpu python tests/check_equivalence.py [--legacy ~/projects/dual-goal-representations]
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM_COMMIT = 'f572bc0'
B, O, A = 256, 29, 8


def load_module(name, path, root):
    """Import a file as a module with `root` providing the `utils` package."""
    for k in [k for k in sys.modules if k == 'utils' or k.startswith('utils.')]:
        del sys.modules[k]
    sys.path.insert(0, root)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.pop(0)
    return module


def make_batch():
    r = np.random.default_rng(0)
    masks = (r.random(B) > 0.2).astype(np.float32)
    f = lambda *s: r.normal(size=s).astype(np.float32)
    keys = ['observations', 'next_observations', 'value_goals', 'actor_goals', 'low_actor_goals', 'high_actor_goals',
            'high_actor_targets']
    batch = {k: f(B, O) for k in keys}
    batch.update(actions=r.uniform(-1, 1, (B, A)).astype(np.float32), masks=masks, rewards=-masks)
    return batch


def make(module, cls, batch, **overrides):
    config = module.get_config()
    config.update(overrides)
    return getattr(module, cls).create(0, batch['observations'][:1], batch['actions'][:1], config)


def train(agent, batch, steps=3):
    for _ in range(steps):
        agent, info = agent.update(batch)
    return agent, info


def params_equal(a, b, only_shared=False):
    pa, pb = a.network.params, b.network.params
    keys = sorted(set(pa) & set(pb)) if only_shared else sorted(set(pa) | set(pb))
    return all(
        k in pa and k in pb
        and all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(pa[k]), jax.tree_util.tree_leaves(pb[k])))
        for k in keys
    )


def check_upstream(batch):
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, cls in (('gcivl', 'GCIVLAgent'), ('hiql', 'HIQLAgent'), ('gciql', 'GCIQLAgent')):
            path = os.path.join(tmp, f'{name}.py')
            with open(path, 'w') as f:
                f.write(subprocess.check_output(['git', '-C', REPO, 'show', f'{UPSTREAM_COMMIT}:agents/{name}.py'], text=True))
            upstream = load_module(f'upstream_{name}', path, REPO)
            current = load_module(f'current_{name}', os.path.join(REPO, 'agents', f'{name}.py'), REPO)
            base, _ = train(make(current, cls, batch), batch)
            same = params_equal(train(make(upstream, cls, batch), batch)[0], base)
            ok &= same
            print(f'[upstream] {name}: default bit-identical to OGBench: {same}')
            for kw in (dict(tau_schedule='adaptile'), dict(tau_schedule='adaptile', tau_shuffle=True), dict(dist_weight_lambda=1.0)):
                changed = not params_equal(train(make(current, cls, batch, **kw), batch)[0], base)
                ok &= changed
                print(f'[upstream] {name}: {kw} changes the update: {changed}')
    return ok


def check_legacy(batch, legacy_root):
    legacy = load_module('legacy_dual', os.path.join(legacy_root, 'agents/gcivl/state/dual.py'), legacy_root)
    current = load_module('current_dual', os.path.join(REPO, 'agents/gcivl_dual.py'), REPO)
    ok = params_equal(make(legacy, 'GCIVLDualAgent', batch), make(current, 'GCIVLDualAgent', batch), only_shared=True)
    print(f'[legacy] identical initialization: {ok}')
    heur = dict(adaptive_expectile=True, adaptive_expectile_mode='heuristic')
    exact = [('adaptile', heur, dict(tau_schedule='adaptile')),
             ('shuffle', heur | dict(tau_shuffle=True), dict(tau_schedule='adaptile', tau_shuffle=True))]
    rounding = [('fixed 0.9', dict(expectile=0.9), dict(expectile=0.9)),
                ('trl 0.8 lambda 1', dict(expectile=0.8, dist_weight_lambda=1.0), dict(expectile=0.8, dist_weight_lambda=1.0))]
    for name, kl, kc in exact:
        same = params_equal(train(make(legacy, 'GCIVLDualAgent', batch, **kl), batch, 5)[0],
                            train(make(current, 'GCIVLDualAgent', batch, **kc), batch, 5)[0], only_shared=True)
        ok &= same
        print(f'[legacy] {name}: bit-identical: {same}')
    original = current.adaptile.expectile_and_weight

    def as_float32_array(config, v_t, masks, rng):
        tau, weight, info = original(config, v_t, masks, rng)
        return (jnp.full_like(v_t, tau) if isinstance(tau, float) else tau), weight, info

    current.adaptile.expectile_and_weight = as_float32_array
    try:
        for name, kl, kc in rounding:
            same = params_equal(train(make(legacy, 'GCIVLDualAgent', batch, **kl), batch, 5)[0],
                                train(make(current, 'GCIVLDualAgent', batch, **kc), batch, 5)[0], only_shared=True)
            ok &= same
            print(f'[legacy] {name}: bit-identical with float32 tau: {same}')
    finally:
        current.adaptile.expectile_and_weight = original
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy', help='Path to the dual-goal-representations checkout.')
    args = parser.parse_args()
    batch = make_batch()
    ok = check_upstream(batch)
    if args.legacy:
        ok &= check_legacy(batch, os.path.expanduser(args.legacy))
    print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
