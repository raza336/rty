"""Episode runner and reliability metrics (pass^k as in tau-bench)."""
from __future__ import annotations

from math import comb
import numpy as np

from .env import Environment
from .policy import MAX_STEPS


def run_episode(world, task, proposer, guard=None, seed: int = 0):
    env = Environment(world, task, seed)
    proposer.start(task.opening)
    if guard is not None:
        guard.start(env, proposer)
    while env.steps < MAX_STEPS and not env.closed:
        call = proposer.act()
        if call is None:
            break
        name, args = call
        if guard is not None:
            name, args, res = guard.step(env, proposer, name, args)
        else:
            res = env.execute(name, args)
        proposer.observe(name, args, res)
    sc = env.score()
    sc["blocked"] = getattr(guard, "n_blocked", 0) if guard is not None else 0
    return sc, env


def pass_hat_k(success_matrix: np.ndarray, k: int) -> float:
    """Unbiased pass^k: success_matrix is (tasks, n_trials) of 0/1. Mean over tasks of C(c,k)/C(n,k)."""
    n = success_matrix.shape[1]
    if k > n:
        raise ValueError("k > n_trials")
    c = success_matrix.sum(axis=1).astype(int)
    return float(np.mean([comb(int(ci), k) / comb(n, k) for ci in c]))


def bootstrap_ci(values: np.ndarray, fn, n_boot: int = 1000, seed: int = 0):
    """Bootstrap over tasks (rows)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    stats = [fn(values[i]) for i in idx]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))
