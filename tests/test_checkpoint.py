"""The part that remembers: a checkpoint restores a run exactly, and resuming equals one long run."""

import subprocess
import sys
from pathlib import Path

import pytest

from lab08_core import InventoryEnv
from shoplearn import checkpoint
from shoplearn.training import new_run, train

ROOT = Path(__file__).resolve().parents[1]


def shoplearn(*args):
    """Run ``python -m shoplearn`` from the repository root."""
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


def test_save_load_round_trip(tmp_path):
    run = new_run(fee=200, seed=4, alpha=0.3, half_life=float("inf"), epsilon=0.1)
    train(run, 137)
    checkpoint.save(run, tmp_path / "ck.json")
    back = checkpoint.load(tmp_path / "ck.json")
    assert back.q.tobytes() == run.q.tobytes()
    assert back.visits.tobytes() == run.visits.tobytes()
    assert (back.fee, back.seed, back.alpha, back.half_life, back.epsilon, back.days_trained,
            back.state) == (200, 4, 0.3, float("inf"), 0.1, 137, run.state)
    assert back.env.get_state() == run.env.get_state()
    assert back.agent_rng.bit_generator.state == run.agent_rng.bit_generator.state
    assert [p.name for p in tmp_path.iterdir()] == ["ck.json"]  # no temporary file left


@pytest.mark.parametrize("first, second", [
    (1, 1), (37, 63), (99, 1), (100, 50), (100, 100), (150, 250), (250, 99), (301, 1),
])
def test_resume_equals_one_long_run(tmp_path, first, second):
    run = new_run(fee=100, seed=9)
    train(run, first)
    checkpoint.save(run, tmp_path / "ck.json")
    resumed = checkpoint.load(tmp_path / "ck.json")
    train(resumed, second)

    whole = new_run(fee=100, seed=9)
    train(whole, first + second)
    assert resumed.q.tobytes() == whole.q.tobytes()
    assert resumed.visits.tobytes() == whole.visits.tobytes()
    assert resumed.days_trained == first + second


def test_resume_does_not_replay_earlier_days(tmp_path, monkeypatch):
    run = new_run(fee=0, seed=1)
    train(run, 180)
    checkpoint.save(run, tmp_path / "ck.json")
    steps = []
    original_step = InventoryEnv.step
    monkeypatch.setattr(InventoryEnv, "step",
                        lambda env, action: steps.append(action) or original_step(env, action))
    resumed = checkpoint.load(tmp_path / "ck.json")
    train(resumed, 20)
    assert len(steps) == 20


def test_cli_resume_in_three_sessions_equals_one_run(tmp_path):
    split, whole = tmp_path / "split.json", tmp_path / "whole.json"
    common = ["--fee", 300, "--seed", 5, "--half-life", "inf", "--epsilon", 0.3]
    assert shoplearn("train", "--days", 60, "--out", split, *common).returncode == 0
    assert shoplearn("train", "--days", 140, "--resume", split, "--out", split, "--fee", 300,
                     "--seed", 5).returncode == 0
    result = shoplearn("train", "--days", 33, "--resume", split, "--out", split, *common)
    assert result.returncode == 0, result.stderr
    assert shoplearn("train", "--days", 233, "--out", whole, *common).returncode == 0

    a, b = checkpoint.load(split), checkpoint.load(whole)
    assert a.q.tobytes() == b.q.tobytes()
    assert a.days_trained == b.days_trained == 233
