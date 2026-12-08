"""What ``evaluate`` and ``compare`` report, as plain dicts ready for ``json.dumps``."""

import hashlib

import numpy as np

from lab08_core import (ShopParams, compare_strategies, greedy_policy, run_value_iteration,
                        score_policy)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Run


def q_sha256(q: np.ndarray) -> str:
    """SHA-256 of the Q table as little-endian float64 bytes, row by row."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(run: Run) -> dict:
    """Score the greedy policy of ``run`` against the optimum of value iteration."""
    params = run.env.params
    policy = greedy_policy(run.q, run.mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": run.days_trained, "fee": run.fee, "seed": run.seed,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(order) for order in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(run.q),
    }


def compare(fee: int, days: int, n_seeds: int) -> dict:
    """The three routes of Lab 07 on one shop, Q-learning with ``days`` days, seeds ``0..n_seeds-1``."""
    result = compare_strategies(ShopParams(order_fixed_cost=fee), GAMMA, backup=bellman_backup,
                                choose_action=epsilon_greedy, update=q_update, q_steps=days,
                                seeds=tuple(range(n_seeds)))
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": result.optimum,
            "routes": result.rows()}
