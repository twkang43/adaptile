import json
import os
import random
import time
from collections import defaultdict

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from agents import agents
from ml_collections import config_flags
from utils.datasets import Dataset, GCDataset, HGCDataset
from utils.env_utils import make_env_and_datasets
from utils.evaluation import evaluate
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_integer('num_seeds', 1, 'Train seeds seed, ..., seed + num_seeds - 1 together in one process (vmap).')
flags.DEFINE_string('env_name', 'antmaze-large-navigate-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')

flags.DEFINE_integer('train_steps', 1000000, 'Number of training steps.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('eval_start', 0, 'Skip evaluations before this step (0 keeps the step-1 evaluation).')
flags.DEFINE_integer('save_interval', 1000000, 'Saving interval.')

flags.DEFINE_integer('eval_tasks', None, 'Number of tasks to evaluate (None for all).')
flags.DEFINE_integer('eval_episodes', 50, 'Number of episodes for each task (50 as in Dual; upstream uses 20).')
flags.DEFINE_float('eval_temperature', 0, 'Actor temperature for evaluation.')
flags.DEFINE_float('eval_gaussian', None, 'Action Gaussian noise for evaluation.')
flags.DEFINE_integer('video_episodes', 1, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_integer('eval_on_cpu', 1, 'Whether to evaluate on CPU.')

config_flags.DEFINE_config_file('agent', 'agents/gciql.py', lock_config=False)


def main(_):
    if FLAGS.num_seeds > 1:
        return main_multi_seed()

    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed)
    setup_wandb(project='adaptile', group=FLAGS.run_group, name=exp_name, mode=os.environ.get('WANDB_MODE', 'online'))

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Set up environment and dataset.
    config = FLAGS.agent
    env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, frame_stack=config['frame_stack'])

    dataset_class = {
        'GCDataset': GCDataset,
        'HGCDataset': HGCDataset,
    }[config['dataset_class']]
    train_dataset = dataset_class(Dataset.create(**train_dataset), config)
    if val_dataset is not None:
        val_dataset = dataset_class(Dataset.create(**val_dataset), config)

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    example_batch = train_dataset.sample(1)
    if config['discrete']:
        # Fill with the maximum action to let the agent know the action space size.
        example_batch['actions'] = np.full_like(example_batch['actions'], env.action_space.n - 1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    # Restore agent.
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()
    for i in tqdm.tqdm(range(1, FLAGS.train_steps + 1), smoothing=0.1, dynamic_ncols=True):
        # Update agent.
        batch = train_dataset.sample(config['batch_size'])
        agent, update_info = agent.update(batch)

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            if val_dataset is not None:
                val_batch = val_dataset.sample(config['batch_size'])
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if (i == 1 and FLAGS.eval_start == 0) or (i % FLAGS.eval_interval == 0 and i >= FLAGS.eval_start):
            if FLAGS.eval_on_cpu:
                eval_agent = jax.device_put(agent, device=jax.devices('cpu')[0])
            else:
                eval_agent = agent
            renders = []
            eval_metrics = {}
            overall_metrics = defaultdict(list)
            task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos
            num_tasks = FLAGS.eval_tasks if FLAGS.eval_tasks is not None else len(task_infos)
            for task_id in tqdm.trange(1, num_tasks + 1):
                task_name = task_infos[task_id - 1]['task_name']
                eval_info, trajs, cur_renders = evaluate(
                    agent=eval_agent,
                    env=env,
                    task_id=task_id,
                    config=config,
                    num_eval_episodes=FLAGS.eval_episodes,
                    num_video_episodes=FLAGS.video_episodes,
                    video_frame_skip=FLAGS.video_frame_skip,
                    eval_temperature=FLAGS.eval_temperature,
                    eval_gaussian=FLAGS.eval_gaussian,
                )
                renders.extend(cur_renders)
                metric_names = ['success']
                eval_metrics.update(
                    {f'evaluation/{task_name}_{k}': v for k, v in eval_info.items() if k in metric_names}
                )
                for k, v in eval_info.items():
                    if k in metric_names:
                        overall_metrics[k].append(v)
            for k, v in overall_metrics.items():
                eval_metrics[f'evaluation/overall_{k}'] = np.mean(v)

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders, n_cols=num_tasks)
                eval_metrics['video'] = video

            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

    train_logger.close()
    eval_logger.close()


def run_evaluation(agent, env, config):
    """Evaluate one (unbatched) agent on all tasks; returns (eval_metrics, renders, num_tasks)."""
    eval_agent = jax.device_put(agent, device=jax.devices('cpu')[0]) if FLAGS.eval_on_cpu else agent
    renders = []
    eval_metrics = {}
    overall_metrics = defaultdict(list)
    task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos
    num_tasks = FLAGS.eval_tasks if FLAGS.eval_tasks is not None else len(task_infos)
    for task_id in tqdm.trange(1, num_tasks + 1):
        task_name = task_infos[task_id - 1]['task_name']
        eval_info, trajs, cur_renders = evaluate(
            agent=eval_agent,
            env=env,
            task_id=task_id,
            config=config,
            num_eval_episodes=FLAGS.eval_episodes,
            num_video_episodes=FLAGS.video_episodes,
            video_frame_skip=FLAGS.video_frame_skip,
            eval_temperature=FLAGS.eval_temperature,
            eval_gaussian=FLAGS.eval_gaussian,
        )
        renders.extend(cur_renders)
        eval_metrics.update({f'evaluation/{task_name}_{k}': v for k, v in eval_info.items() if k == 'success'})
        if 'success' in eval_info:
            overall_metrics['success'].append(eval_info['success'])
    for k, v in overall_metrics.items():
        eval_metrics[f'evaluation/overall_{k}'] = np.mean(v)
    return eval_metrics, renders, num_tasks


def main_multi_seed():
    """Train seeds FLAGS.seed, ..., FLAGS.seed + num_seeds - 1 together, with the update vmapped over seeds.

    Each seed gets its own run directory (flags.json with its own seed, train.csv, eval.csv), wandb run and numpy RNG
    state. Dataset sampling, validation sampling and evaluation for seed s draw from the same numpy stream as a
    single-seed run with --seed=s, so a multi-seed run repeats the single-seed runs up to floating-point differences
    of the batched computation (and the evaluation environment, which is shared across seeds).
    """
    if FLAGS.restore_path is not None:
        raise ValueError('--restore_path is not supported with --num_seeds > 1.')
    seeds = [FLAGS.seed + k for k in range(FLAGS.num_seeds)]
    mode = os.environ.get('WANDB_MODE', 'online')
    base_flags = get_flag_dict()

    save_dirs, runs = [], []
    for seed in seeds:
        exp_name = get_exp_name(seed)
        seed_flags = dict(base_flags, seed=seed, num_seeds=FLAGS.num_seeds, seed_group=seeds)
        run = setup_wandb(
            project='adaptile', group=FLAGS.run_group, name=exp_name, mode=mode, reinit='create_new', config=seed_flags
        )
        save_dir = os.path.join(FLAGS.save_dir, 'adaptile', FLAGS.run_group, exp_name)
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, 'flags.json'), 'w') as f:
            json.dump(seed_flags, f)
        save_dirs.append(save_dir)
        runs.append(run)

    config = FLAGS.agent
    env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, frame_stack=config['frame_stack'])
    dataset_class = {'GCDataset': GCDataset, 'HGCDataset': HGCDataset}[config['dataset_class']]
    train_dataset = dataset_class(Dataset.create(**train_dataset), config)
    if val_dataset is not None:
        val_dataset = dataset_class(Dataset.create(**val_dataset), config)

    # One numpy RNG state per seed, swapped in around every use of the global numpy RNG.
    rng_states = []
    for seed in seeds:
        np.random.seed(seed)
        rng_states.append(np.random.get_state())

    def with_seed(k, fn):
        np.random.set_state(rng_states[k])
        out = fn()
        rng_states[k] = np.random.get_state()
        return out

    agent_class = agents[config['agent_name']]
    single_agents = []
    for k, seed in enumerate(seeds):
        random.seed(seed)
        example_batch = with_seed(k, lambda: train_dataset.sample(1))
        if config['discrete']:
            example_batch['actions'] = np.full_like(example_batch['actions'], env.action_space.n - 1)
        single_agents.append(agent_class.create(seed, example_batch['observations'], example_batch['actions'], config))
    treedef = jax.tree_util.tree_structure(single_agents[0])
    agent = jax.tree_util.tree_unflatten(
        treedef, [jax.numpy.stack(v) for v in zip(*[jax.tree_util.tree_leaves(a) for a in single_agents])]
    )
    del single_agents

    def unstack(tree, k):
        return jax.tree_util.tree_map(lambda x: x[k], tree)

    def stacked_batch(dataset):
        batches = [with_seed(k, lambda: dataset.sample(config['batch_size'])) for k in range(len(seeds))]
        return jax.tree_util.tree_map(lambda *xs: np.stack(xs), *batches)

    update = jax.jit(jax.vmap(lambda a, b: a.update(b)))
    total_loss = jax.jit(jax.vmap(lambda a, b: a.total_loss(b, grad_params=None)))

    train_loggers = [CsvLogger(os.path.join(d, 'train.csv')) for d in save_dirs]
    eval_loggers = [CsvLogger(os.path.join(d, 'eval.csv')) for d in save_dirs]
    first_time = time.time()
    last_time = time.time()
    for i in tqdm.tqdm(range(1, FLAGS.train_steps + 1), smoothing=0.1, dynamic_ncols=True):
        agent, update_info = update(agent, stacked_batch(train_dataset))

        if i % FLAGS.log_interval == 0:
            val_info = total_loss(agent, stacked_batch(val_dataset))[1] if val_dataset is not None else None
            epoch_time = (time.time() - last_time) / FLAGS.log_interval
            total_time = time.time() - first_time
            last_time = time.time()
            for k in range(len(seeds)):
                train_metrics = {f'training/{key}': v for key, v in unstack(update_info, k).items()}
                if val_info is not None:
                    train_metrics.update({f'validation/{key}': v for key, v in unstack(val_info, k).items()})
                train_metrics['time/epoch_time'] = epoch_time
                train_metrics['time/total_time'] = total_time
                runs[k].log(train_metrics, step=i)
                train_loggers[k].log(train_metrics, step=i)

        if (i == 1 and FLAGS.eval_start == 0) or (i % FLAGS.eval_interval == 0 and i >= FLAGS.eval_start):
            for k in range(len(seeds)):
                eval_metrics, renders, num_tasks = with_seed(k, lambda: run_evaluation(unstack(agent, k), env, config))
                if FLAGS.video_episodes > 0:
                    eval_metrics['video'] = get_wandb_video(renders=renders, n_cols=num_tasks)
                runs[k].log(eval_metrics, step=i)
                eval_loggers[k].log(eval_metrics, step=i)

        if i % FLAGS.save_interval == 0:
            for k in range(len(seeds)):
                save_agent(unstack(agent, k), save_dirs[k], i)

    for logger in train_loggers + eval_loggers:
        logger.close()
    for run in runs:
        run.finish()


if __name__ == '__main__':
    app.run(main)
