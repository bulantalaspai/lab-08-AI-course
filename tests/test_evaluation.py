"""``evaluate`` and ``compare`` print one JSON object that agrees with ``lab08_core``."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from lab08_core import ShopParams, run_q_learning, run_value_iteration
from shoplearn import checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA

ROOT = Path(__file__).resolve().parents[1]


def shoplearn(*args):
    """Run ``python -m shoplearn`` from the repository root."""
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


def test_evaluate_prints_the_contract(tmp_path):
    ck = tmp_path / "ck.json"
    assert shoplearn("train", "--fee", 200, "--days", 120, "--seed", 3, "--out", ck).returncode == 0
    shoplearn("train", "--fee", 200, "--days", 180, "--seed", 3, "--resume", ck, "--out", ck)
    result = shoplearn("evaluate", ck)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)  # fails if there is more than one object

    params = ShopParams(order_fixed_cost=200)
    reference = run_q_learning(params, GAMMA, 300, 3, epsilon_greedy, q_update)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    q = checkpoint.load(ck).q
    assert report["days_trained"] == 300 and report["fee"] == 200 and report["seed"] == 3
    assert report["score"] == reference.score
    assert report["optimum"] == optimum
    assert report["regret"] == optimum - reference.score
    assert report["policy"] == reference.policy.probs.argmax(axis=1).tolist()
    assert len(report["policy"]) == 11
    assert q.shape == (11, 11) and np.isneginf(q[10, 1:]).all()
    assert report["q_sha256"] == hashlib.sha256(
        np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def test_compare_prints_one_entry_per_route():
    result = shoplearn("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 300, 2)
    assert report["optimum"] == run_value_iteration(
        ShopParams(order_fixed_cost=200), GAMMA, bellman_backup).score
    routes = {row["route"]: row for row in report["routes"]}
    assert list(routes) == ["order-up-to sweep", "value iteration", "Q-learning"]
    assert [row["runs"] for row in report["routes"]] == [2, 1, 2]
    assert routes["value iteration"]["regret_mean"] == 0.0
    assert {"regret_mean", "score_sd"} <= set(routes["Q-learning"])
