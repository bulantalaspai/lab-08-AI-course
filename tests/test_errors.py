"""Every error exits non-zero with a short message on stderr, no traceback, and no ``--out``."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from shoplearn import checkpoint
from shoplearn.training import new_run, train

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ["train", "--fee", "100", "--days", "5", "--seed", "2"]


def shoplearn(*args):
    """Run ``python -m shoplearn`` from the repository root."""
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


def assert_fails_cleanly(result, out=None):
    """Non-zero exit, a short stderr message, no traceback, and ``out`` not written."""
    assert result.returncode != 0
    assert result.stderr.strip() and len(result.stderr.splitlines()) <= 5
    assert "Traceback" not in result.stderr
    assert result.stdout == ""
    if out is not None:
        assert not out.exists()


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    """A valid checkpoint: fee 100, seed 2, 150 days, default settings."""
    run = new_run(fee=100, seed=2)
    train(run, 150)
    path = tmp_path_factory.mktemp("good") / "good.json"
    checkpoint.save(run, path)
    return path


def broken_checkpoints(good: Path, folder: Path) -> dict[str, Path]:
    """Checkpoints that are missing, truncated, damaged or of another format version."""
    text = good.read_text(encoding="utf-8")
    data = json.loads(text)
    position = text.index(data["q"]["f8_base64"]) + 10
    flipped = "A" if text[position] != "A" else "B"
    newer = dict(data, version=2)
    files = {
        "missing": folder / "missing.json",
        "truncated": text[: len(text) // 2],
        "empty": "",
        "damaged": text[:position] + flipped + text[position + 1:],
        "not a checkpoint": json.dumps({"hello": "world"}),
        "wrong version": json.dumps(newer),
    }
    paths = {}
    for name, content in files.items():
        if isinstance(content, Path):
            paths[name] = content
        else:
            paths[name] = folder / f"{name.replace(' ', '_')}.json"
            paths[name].write_text(content, encoding="utf-8")
    return paths


BROKEN = ["missing", "truncated", "empty", "damaged", "not a checkpoint", "wrong version"]


@pytest.mark.parametrize("kind", BROKEN)
def test_evaluate_rejects_broken_checkpoint(good, tmp_path, kind):
    result = shoplearn("evaluate", broken_checkpoints(good, tmp_path)[kind])
    assert_fails_cleanly(result)
    assert "checkpoint" in result.stderr


@pytest.mark.parametrize("kind", BROKEN)
def test_resume_rejects_broken_checkpoint(good, tmp_path, kind):
    out = tmp_path / "out.json"
    result = shoplearn(*TRAIN, "--resume", broken_checkpoints(good, tmp_path)[kind], "--out", out)
    assert_fails_cleanly(result, out)
    if kind == "wrong version":
        assert "version" in result.stderr


@pytest.mark.parametrize("args", [
    ["--days", 5, "--seed", 2],                     # no --fee
    ["--fee", 100, "--seed", 2],                    # no --days
    ["--fee", 100, "--days", 5],                    # no --seed
    [*TRAIN[1:], "--fee", -1],
    [*TRAIN[1:], "--fee", 1.5],
    [*TRAIN[1:], "--days", 0],
    [*TRAIN[1:], "--seed", -1],
    [*TRAIN[1:], "--alpha", 0],
    [*TRAIN[1:], "--alpha", 1.5],
    [*TRAIN[1:], "--alpha", "nan"],
    [*TRAIN[1:], "--half-life", 0],
    [*TRAIN[1:], "--half-life", "-inf"],
    [*TRAIN[1:], "--epsilon", -0.1],
    [*TRAIN[1:], "--epsilon", 1.5],
    [*TRAIN[1:], "--epsilon", "x"],
])
def test_train_rejects_bad_arguments(tmp_path, args):
    out = tmp_path / "out.json"
    assert_fails_cleanly(shoplearn("train", *args, "--out", out), out)


def test_train_requires_out():
    assert_fails_cleanly(shoplearn(*TRAIN))


@pytest.mark.parametrize("args", [
    ["evaluate"],
    ["compare", "--days", 10, "--n-seeds", 2],
    ["compare", "--fee", 0, "--days", 0, "--n-seeds", 2],
    ["compare", "--fee", 0, "--days", 10, "--n-seeds", 1],
    ["compare", "--fee", -5, "--days", 10, "--n-seeds", 2],
    [],
])
def test_other_commands_reject_bad_arguments(args):
    assert_fails_cleanly(shoplearn(*args))


@pytest.mark.parametrize("option, value", [
    ("--fee", 101), ("--seed", 3), ("--alpha", 0.4), ("--half-life", "inf"), ("--epsilon", 0.1),
])
def test_resume_with_other_settings_is_rejected(good, tmp_path, option, value):
    out = tmp_path / "out.json"
    args = dict(zip(TRAIN[1::2], TRAIN[2::2]), **{option: value})
    result = shoplearn("train", *[x for pair in args.items() for x in pair],
                       "--resume", good, "--out", out)
    assert_fails_cleanly(result, out)
    assert option in result.stderr and "does not match" in result.stderr


def test_failed_resume_leaves_the_checkpoint_untouched(good, tmp_path):
    copy = tmp_path / "ck.json"
    copy.write_bytes(good.read_bytes())
    result = shoplearn("train", "--fee", 999, "--days", 5, "--seed", 2, "--resume", copy,
                       "--out", copy)
    assert_fails_cleanly(result)
    assert copy.read_bytes() == good.read_bytes()


def test_unwritable_out_is_reported(tmp_path):
    out = tmp_path / "no_such_folder" / "out.json"
    result = shoplearn(*TRAIN, "--out", out)
    assert_fails_cleanly(result, out)
    assert "cannot write" in result.stderr
