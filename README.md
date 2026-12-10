# shoplearn — a Q-learning shop manager that remembers

![tests](https://github.com/bulantalaspai/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)

Lab 08, Reinforcement Learning, Narxoz University.

`shoplearn` learns how many units a small shop should order each morning (the shop of
`lab08_core.py`) with tabular Q-learning, using my three functions from Lab 07. It saves everything
it needs in a checkpoint file, so training can stop and continue in a later session. Training A days
and then resuming for B days gives the same Q table, bit for bit, as A + B days in one run.

## Install

You need Python 3.12 and git. From a fresh clone:

```
git clone https://github.com/bulantalaspai/lab-08-AI-course.git
cd lab-08-AI-course
```

Windows (PowerShell):

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux:

```
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, first run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` (this affects the current window only).

Run every command below from the repository root, with the environment active.

## Train

Train for 2000 days with a delivery fee of 200 tenge and seed 0:

```
python -m shoplearn train --fee 200 --days 2000 --seed 0 --out shop.ckpt
```

```
trained 2000 days (2000 in total), saved to shop.ckpt
```

## Resume

Continue the same run for 1000 more days. `--fee` and `--seed` must match the checkpoint, and
`--out` may be the same file:

```
python -m shoplearn train --fee 200 --days 1000 --seed 0 --resume shop.ckpt --out shop.ckpt
```

```
trained 1000 days (3000 in total), saved to shop.ckpt
```

## Evaluate

```
python -m shoplearn evaluate shop.ckpt
```

prints one JSON object:

```
{"days_trained": 3000, "fee": 200, "seed": 0, "score": 5432.083278649931, "optimum": 6065.478214693594, "regret": 633.3949360436627, "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0], "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

- `score`: exact expected discounted return (γ = 0.95) of the greedy policy of the table.
- `optimum`: the score of value iteration with my `bellman_backup`; `regret = optimum - score`.
- `policy`: the order for stock 0, 1, …, 10.
- `q_sha256`: SHA-256 of the Q table as little-endian float64 bytes.

To check that resuming changed nothing, train 3000 days in one go and compare:

```
python -m shoplearn train --fee 200 --days 3000 --seed 0 --out one-go.ckpt
python -m shoplearn evaluate one-go.ckpt
```

The output is identical, including `q_sha256` `4f2ac755…812180`.

## Compare the three routes of Lab 07

```
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

prints one JSON object with the optimum and one entry per route, as in `Comparison.rows()`. The
main numbers from my run:

| route | runs | mean score | score sd | mean regret |
|---|---|---|---|---|
| order-up-to sweep | 3 | 5082.2 | 0.0 | 983.3 |
| value iteration | 1 | 6065.5 | 0.0 | 0.0 |
| Q-learning (3000 days) | 3 | 5499.3 | 222.8 | 566.2 |

`seconds_per_run` is wall-clock time and differs between runs; every other number is the same each
time.

## Run the tests

```
python -m pytest
```

My run: `63 passed`. The same tests run on GitHub Actions on every push
(`.github/workflows/tests.yml`).

## Command reference

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train in this run (`compare`: Q-learning days) | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write | a path | required |
| `--resume` | checkpoint to continue from | a path | none |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration | [0, 1] | 0.2 |
| `--n-seeds` | seeds 0 … K−1 for `compare` | integer ≥ 2 | required |

With `--resume`, the saved `--alpha`, `--half-life` and `--epsilon` apply; if you give them, they
must match the checkpoint.

If something is wrong (a missing, damaged or wrong-version checkpoint, a missing or out-of-range
argument, or a resume whose settings do not match), the program prints one short message on
standard error, exits with a non-zero code and does not write `--out`. For example:

```
python -m shoplearn train --fee 200 --days 10 --seed 1 --resume shop.ckpt --out shop.ckpt
error: --seed 1 does not match the checkpoint shop.ckpt (--seed 0)
```

## Repository layout

| path | what it is |
|---|---|
| `shoplearn/learners.py` | my Lab 07 functions: `bellman_backup`, `epsilon_greedy`, `q_update` |
| `shoplearn/training.py` | the Q-learning loop of `run_q_learning`, able to stop after any day |
| `shoplearn/checkpoint.py` | saving and loading a checkpoint |
| `shoplearn/evaluation.py` | what `evaluate` and `compare` print |
| `shoplearn/__main__.py` | the command line |
| `lab08_core.py` | the shop and the comparison harness (supplied, unchanged) |
| `tests/` | pytest tests |
| `DESIGN.md` | what is saved and why, tool choices, failure behaviour, AI use |
