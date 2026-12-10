# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 × 11, `-inf` where the order does not fit) | Saved, as base64 of its `<f8` bytes | It is what was learned; the next update, the greedy policy and `q_sha256` all come from it. The bytes keep every bit, `-inf` included. |
| Visit count of each (stock, order) pair | Saved, as base64 of its `<f8` bytes | The step size of the next update of a pair is `alpha / (1 + visits / half_life)`. |
| Current stock (`state`) | Saved | It is the state of the next day. On loading it must equal the shop's stock. |
| Shop state from `env.get_state()`: stock, day within the 100-day episode, demand generator | Saved | The day counter decides when the episode is cut and the shop reset; the generator state gives the next demands. |
| Agent's random generator state | Saved | It gives the next exploration draws. |
| `days_trained` | Saved | `evaluate` reports it. On loading it must equal the sum of the visit counts. |
| `fee`, `seed` | Saved | They define the run; a resume must give the same values. |
| `alpha`, `half_life`, `epsilon` | Saved, with `float.hex` (keeps `inf`) | A resume continues with the same settings unless they are given, and then they must match. |
| Format name, format version, SHA-256 of the content | Saved | They reject a file that is not a checkpoint, of another version, or damaged. |
| Shop parameters and legal-order mask | Recomputed from `fee` | They follow from the fee; saving them would only allow a file that contradicts itself. |
| Greedy policy, `score`, `regret`, `q_sha256` | Recomputed from Q in `evaluate` | They are functions of Q alone. |
| `optimum` | Recomputed by value iteration with my `bellman_backup` | It depends only on the fee and is cheap: the value-iteration route took 0.0087 s per run in my `compare` run. |

**Why not save only the fee, the seed and the number of days, and replay?** The cost grows with
every day trained. Training 1,000,000 days took 17.87 s. Resuming the checkpoint of those days for
one more day took 0.35 s, and the checkpoint stayed small: 3,519 bytes after 1,000,001 days, against
3,515 bytes after 3,000 days. Replay is also fragile. It gives the same table only if every step on
the way produces the same bits: the same numpy random streams (`SeedSequence.spawn`, PCG64,
`rng.choice`), the same floating-point arithmetic, and unchanged `learners.py`, `lab08_core.py` and
default settings. A numpy upgrade or a bug fix in `epsilon_greedy` would quietly turn the "same"
past days into a different table. A checkpoint keeps the state that was actually reached, and the
assignment requires that resuming does not replay earlier days.

## 2. Tools and storage

- **Checkpoint format.** I chose JSON: arrays as base64 of their little-endian float64 bytes,
  single floats as `float.hex`, plus a format version and a SHA-256 checksum. I considered `pickle`.
  JSON holds the nested generator states from `get_state()` as they are, can be read in a text
  editor, and runs no code when loaded, which `pickle` does. Plain JSON numbers would not do,
  because `inf` and `-inf` are not valid JSON; base64 bytes and `float.hex` keep every bit. The
  checksum catches damage that still parses, such as one changed character.
- **Command line library.** I chose `argparse`; the alternative was `click`. `argparse` is in the
  standard library, so there is no extra dependency to pin. Sub-commands cover `train`, `evaluate`
  and `compare`, and a `type=` function per argument checks its allowed range. A bad argument then
  gives a usage message and exit code 2 with no traceback.
- **Test tool.** I chose `pytest`; the alternative was `unittest`. `pytest.mark.parametrize` runs one
  test over eight (A, B) resume splits and 41 error cases. `tmp_path` gives each test its own
  folder, and `monkeypatch` counts `InventoryEnv.step` calls to show that a resume does not replay
  days.
- **Dependency pinning.** I chose `requirements.txt` with exact `==` versions; the alternative was
  `uv` with `uv.lock`. It needs only `pip`, which comes with Python. It pins pytest's own
  dependencies too, and colorama only on Windows. I checked it in a fresh Python 3.12 environment.
  I did not add `-e .`: the program runs from the repository root, and `pythonpath = ["."]` in
  `pyproject.toml` lets the tests import `lab08_core` and `shoplearn`.
- **CI.** I chose GitHub Actions; the alternative was running the tests only on my computer. The
  repository is on GitHub, and the workflow runs the tests on every push. It uses Ubuntu with
  Python 3.12, the version the program is checked with, so it also shows that the pins install on
  Linux.

## 3. Failure behaviour

In every case below the program exits with a non-zero code, prints one short `error:` line (for
argument errors, the usage line and an `error:` line) on standard error, shows no traceback, and
writes nothing to `--out`. It loads and checks everything, and trains, before it writes the file.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | `error: checkpoint not found: FILE`, exit 1 | `tests/test_errors.py::test_evaluate_rejects_broken_checkpoint[missing]` and `test_resume_rejects_broken_checkpoint[missing]` |
| Checkpoint truncated or empty | `error: damaged checkpoint FILE: …` with the JSON error, exit 1 | the same two tests, `[truncated]` and `[empty]` |
| Checkpoint damaged but still valid JSON | `error: damaged checkpoint FILE: checksum does not match the content`, exit 1 | the same two tests, `[damaged]` |
| JSON that is not a shoplearn checkpoint | `error: damaged checkpoint FILE: not a shoplearn checkpoint`, exit 1 | the same two tests, `[not a checkpoint]` |
| Checkpoint of another format version | `error: checkpoint FILE has format version 2, this program reads version 1`, exit 1 | the same two tests, `[wrong version]` |
| Missing or out-of-range argument | argparse usage and `error: argument --days: '0' is not allowed, must be an integer >= 1`, exit 2 | `test_train_rejects_bad_arguments`, `test_train_requires_out`, `test_other_commands_reject_bad_arguments` |
| Resume whose settings do not match | `error: --seed 1 does not match the checkpoint shop.ckpt (--seed 0)`, exit 1; the checkpoint is left as it was | `test_resume_with_other_settings_is_rejected`, `test_failed_resume_leaves_the_checkpoint_untouched` |
| `--out` cannot be written (no such folder) | `error: cannot write checkpoint FILE: …`, exit 1 | `test_unwritable_out_is_reported` |
| Program stopped while writing | The new file is written to a temporary file and then renamed over `--out` (`os.replace`), so `--out` holds the old checkpoint or the new one, never half of one | not tested directly; `tests/test_checkpoint.py::test_save_load_round_trip` checks that no temporary file is left behind |

**A failure the program does not handle: a huge fee.** `--fee` accepts any integer ≥ 0, as the
contract says. With a fee of 10^309 (`--fee 1` followed by 309 zeros, 100 days), the day's reward
no longer fits in a float64 and the program stops with a traceback ending in
`OverflowError: int too large to convert to float`. It exits with code 1 and does not write `--out`.
To handle it, `main` could catch `OverflowError` and print a short message, or the fee could be
checked at parse time against the largest float64. That second option would add an upper limit
that the assignment does not have, so I left the fee unlimited.

## 4. AI-use declaration

I used **Claude Code** (the Claude Opus 5.5 model, in the VS Code extension) as a coding agent.

- **What for:** building the program in nine stages that I set out, with the requirements for
  each: package skeleton, learners and their test, pinned dependencies, CI, the training loop,
  checkpoints and `--resume`, `evaluate` and `compare`, error handling, and this documentation. It
  also ran the tests and the commands whose output is quoted in `README.md` and in this file.
- **Files it produced:** `shoplearn/__init__.py`, `shoplearn/__main__.py`,
  `shoplearn/training.py`, `shoplearn/checkpoint.py`, `shoplearn/evaluation.py`, every file in
  `tests/`, `requirements.txt`, `pyproject.toml`, `.github/workflows/tests.yml`, the `*.ckpt` line
  in `.gitignore`, and the drafts of `README.md` and this `DESIGN.md`.
- **Not produced by it:** the three functions in `shoplearn/learners.py` are mine from Lab 07; Claude
  copied them unchanged from my Lab 07 notebook. `lab08_core.py` is supplied by the course and is
  unchanged.
- **My part:** I planned the stages and set what each must do. I read each stage's result and made
  every commit myself. I decided on the changes along the way: `actions/checkout@v4` and
  `actions/setup-python@v5` in the workflow, and leaving the huge-fee overflow unhandled (section 3).
