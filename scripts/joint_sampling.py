"""Sample one on-policy batch with its two common-random-number inventory branches."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import multiprocessing
import pickle

import torch

from safe_rl_v2.grid_pv_learning import return_targets
from safe_rl_v2.solver_free_guard import forbid_online_optimization


@contextmanager
def sampling_pool(workers):
    """The caller samples the actor. Each auxiliary worker owns its environment."""
    if workers == 1:
        yield None
    elif workers == 3:
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=torch.set_num_threads, initargs=(1,)) as pool:
            yield pool
    else:
        raise ValueError('sampling requires one or three processes')


def _critic_branch(policy, cfg, dates, folder, cursor, queue, average_signal, soc):
    from scripts.train_grid_pv_control import sequence

    rng = torch.Generator().manual_seed(100000 + cursor)
    label = f'critic_{cursor + 1:03}_soc{int(soc)}'
    _, samples, _, _ = sequence(policy, cfg, rng, dates, folder, label, training=True,
                                 energy=soc, queue=queue)
    _, targets = return_targets(samples, cfg, average_signal=average_signal)
    return [t.state for t in samples], targets


def _worker_branch(policy_bytes, *args):
    # Keep the solver guard active in spawned interpreters. Return ordinary bytes
    # to avoid opening a shared-memory file descriptor for every observation.
    with forbid_online_optimization():
        result = _critic_branch(pickle.loads(policy_bytes), *args)
    return pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)


def collect_batch(pool, policy, cfg, rng, dates, folder, cursor, energy, queue, average_signal):
    from scripts.train_grid_pv_control import sequence

    args = (cfg, dates, folder, cursor, queue, average_signal)
    inventories = (10., 90.)
    if pool is not None:
        frozen = pickle.dumps(policy, protocol=pickle.HIGHEST_PROTOCOL)
        futures = [pool.submit(_worker_branch, frozen, *args, soc) for soc in inventories]

    # sequence owns a copy of its opening queue. Only the actor's closing state
    # and RNG are carried into the next batch.
    rows, batch, energy, next_queue = sequence(policy, cfg, rng, dates, folder,
        f'batch_{cursor + 1:03}', training=True, energy=energy, queue=queue)
    adv, actor_target = return_targets(batch, cfg, average_signal=average_signal)
    states = [t.state for t in batch]
    targets = [actor_target]
    starts = []
    branches = (_critic_branch(policy, *args, soc) for soc in inventories) if pool is None else (
        pickle.loads(f.result()) for f in futures)
    for extra_states, extra_target in branches:
        starts.append(len(states))
        states.extend(extra_states)
        targets.append(extra_target)
    return rows, batch, energy, next_queue, adv, states, torch.cat(targets), tuple(starts)
