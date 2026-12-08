"""Training in one go reproduces the Q table of ``lab08_core.run_q_learning`` bit for bit."""

import numpy as np
import pytest

from lab08_core import ShopParams, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, new_run, train


def reference_q(fee, seed, days, alpha, half_life, epsilon):
    """The final Q table of ``run_q_learning``, captured through the ``update`` it calls."""
    seen = []

    def spy_update(q, *args):
        seen.append(q)
        q_update(q, *args)

    run_q_learning(ShopParams(order_fixed_cost=fee), GAMMA, days, seed, epsilon_greedy,
                   spy_update, alpha, half_life, epsilon)
    return seen[-1]


@pytest.mark.parametrize("fee, seed, days, alpha, half_life, epsilon", [
    (0, 0, 1, 0.5, 50.0, 0.2),
    (200, 7, 250, 0.5, 50.0, 0.2),
    (500, 3, 1000, 1.0, float("inf"), 0.0),
    (50, 11, 399, 0.1, 5.0, 1.0),
])
def test_train_matches_run_q_learning(fee, seed, days, alpha, half_life, epsilon):
    run = new_run(fee, seed, alpha, half_life, epsilon)
    train(run, days)
    expected = reference_q(fee, seed, days, alpha, half_life, epsilon)
    assert run.q.tobytes() == expected.tobytes()
    assert run.days_trained == days
    assert run.visits.sum() == days


def test_new_run_starts_empty():
    run = new_run(fee=0, seed=0)
    assert run.days_trained == 0
    assert np.isneginf(run.q[~run.mask]).all() and (run.q[run.mask] == 0).all()
