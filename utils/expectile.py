"""Adaptile: a state-goal-dependent expectile for IQL/IVL-style value learning, plus its controls.

Agents call `expectile_and_weight` inside their value loss. With the defaults added by `add_config`
(tau_schedule='fixed', tau_shuffle=False, dist_weight_lambda=0) the loss is the agent's usual fixed-expectile loss.

Options:
- tau_schedule='adaptile': per-sample expectile from the temporal distance implied by the target value
  (far state-goal pairs get a lower expectile, near pairs a higher one).
- tau_shuffle=True: control for 'adaptile'; permutes the per-sample expectiles within the batch, keeping their
  distribution but removing the link to distance.
- dist_weight_lambda>0: control from TRL (Park et al., ICLR 2026); multiplies each sample's loss by
  (1 + distance)^(-lambda) instead of changing the expectile.

The formulas match the code that produced the antmaze-large kill-test results
(dual-goal-representations, agents/gcivl/state/dual.py), so results from that code remain valid.
"""

import jax
import jax.numpy as jnp

TAU_MIN, TAU_MID, TAU_MAX = 0.5, 0.7, 0.9


def add_config(config):
    """Add the Adaptile options to an agent config. The defaults keep the original fixed-expectile behavior."""
    config.tau_schedule = 'fixed'  # 'fixed' (use config.expectile) or 'adaptile'.
    config.tau_shuffle = False  # Control: shuffle Adaptile expectiles within the batch.
    config.dist_weight_lambda = 0.0  # Control: TRL-style distance re-weighting; 0 disables it.
    return config


def temporal_distance_from_v(v, discount, epsilon=1e-6):
    """Steps to the goal implied by a value under the '0 if s == g else -1' reward: V = -(1 - discount^d) / (1 - discount)."""
    log_gamma = jnp.log(discount + 1e-8)
    v_min, v_max = (-1.0 / (1.0 - discount)), 0.0
    v_clipped = jnp.clip(v, v_min + epsilon, v_max - epsilon)
    return jnp.log(jnp.maximum((1.0 - discount) * v_clipped + 1.0, epsilon)) / log_gamma


def adaptile_tau(v_t, discount, epsilon=1e-6):
    """Per-sample expectile from batch statistics of the temporal distance.

    Distances at or below the batch mean map linearly from TAU_MAX (batch minimum) to TAU_MID (mean); distances above
    the mean map linearly from TAU_MID to TAU_MIN (batch maximum).
    """
    v_t = jax.lax.stop_gradient(v_t)
    td = temporal_distance_from_v(v_t, discount, epsilon)

    b_min = jnp.min(td)
    b_max = jnp.max(td)
    b_mean = jnp.mean(td)

    denom_lower = jnp.maximum(b_mean - b_min, epsilon)
    denom_upper = jnp.maximum(b_max - b_mean, epsilon)

    tau_lower = TAU_MAX - (TAU_MAX - TAU_MID) * (td - b_min) / denom_lower
    tau_upper = TAU_MID - (TAU_MID - TAU_MIN) * (td - b_mean) / denom_upper

    tau = jnp.where(td <= b_mean, tau_lower, tau_upper)
    return jnp.clip(jnp.nan_to_num(tau, nan=TAU_MID), TAU_MIN, TAU_MAX)


def shuffle_within_masks(tau, masks, rng):
    """Permute tau among samples with the same mask.

    Current-goal samples (mask 0) have a constant target, so they are permuted separately; this keeps the tau
    distribution of the bootstrapped samples (mask 1) identical to the unshuffled one.
    """
    noise = jax.random.uniform(rng, tau.shape)
    dst = jnp.argsort(masks)
    src = jnp.lexsort((noise, masks))
    return tau.at[dst].set(tau[src])


def expectile_and_weight(config, v_t, masks, rng):
    """Return (per-sample expectile, per-sample loss weight or None, info dict).

    Args:
        config: Agent config with the keys from `add_config`, 'expectile' and 'discount'.
        v_t: Target-network value estimate of each (state, goal) pair, shape (batch,).
        masks: Batch masks (0 where the goal is the current state), shape (batch,).
        rng: PRNG key; only used when tau_shuffle is on.
    """
    if config['tau_schedule'] == 'adaptile':
        tau = jax.lax.stop_gradient(adaptile_tau(v_t, config['discount']))
        if config['tau_shuffle']:
            tau = shuffle_within_masks(tau, masks, rng)
    elif config['tau_schedule'] == 'fixed':
        if config['tau_shuffle']:
            raise ValueError('tau_shuffle requires tau_schedule="adaptile".')
        # Keep a Python float, as upstream: `1 - expectile` then rounds exactly like the original code.
        tau = config['expectile']
    else:
        raise ValueError(f"Unknown tau_schedule: {config['tau_schedule']}")
    tau_arr = jnp.asarray(tau)
    info = {'tau_mean': tau_arr.mean(), 'tau_min': tau_arr.min(), 'tau_max': tau_arr.max()}

    weight = None
    if config['dist_weight_lambda'] > 0:
        td = temporal_distance_from_v(jax.lax.stop_gradient(v_t), config['discount'])
        weight = (1.0 + td) ** (-config['dist_weight_lambda'])
        info |= {'dist_weight_mean': weight.mean(), 'dist_weight_min': weight.min()}
    return tau, weight, info


def weighted_mean(loss, weight):
    """Mean of a per-sample loss, optionally multiplied by per-sample weights."""
    return (loss if weight is None else loss * weight).mean()
