"""Save a ``Run`` to a checkpoint file and load it back exactly as it was.

The file is JSON. Every float is stored bit for bit: arrays as base64 of their ``<f8`` bytes,
single numbers with ``float.hex`` (both keep ``inf`` and ``-inf``). A SHA-256 checksum of the
content catches a damaged or truncated file, and ``load`` validates everything before it returns.
"""

import base64
import binascii
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.training import Run

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint cannot be written, or is missing, damaged or of a version this program does not read."""


def save(run: Run, path: str | os.PathLike) -> None:
    """Write ``run`` to ``path`` atomically: the file is either the old one or the new one.

    Raises:
        CheckpointError: If the file cannot be written (no such folder, no permission, ...).
    """
    body = {
        "format": FORMAT, "version": VERSION,
        "fee": run.fee, "seed": run.seed, "days_trained": run.days_trained,
        "alpha": run.alpha.hex(), "half_life": run.half_life.hex(), "epsilon": run.epsilon.hex(),
        "q": _encode_array(run.q), "visits": _encode_array(run.visits),
        "state": run.state, "env": run.env.get_state(), "agent_rng": run.agent_rng.bit_generator.state,
    }
    text = json.dumps({**body, "sha256": _checksum(body)}, indent=1)
    path = Path(path)
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise
    except OSError as exc:
        raise CheckpointError(f"cannot write checkpoint {path}: {exc.strerror or exc}") from None


def load(path: str | os.PathLike) -> Run:
    """Read and validate the checkpoint at ``path``.

    Raises:
        CheckpointError: If the file is missing, unreadable, damaged or of another version.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError("not a shoplearn checkpoint")
        if data.get("version") != VERSION:
            raise CheckpointError(f"checkpoint {path} has format version {data.get('version')!r}, "
                                  f"this program reads version {VERSION}")
        checksum = data.pop("sha256", None)
        if checksum != _checksum(data):
            raise ValueError("checksum does not match the content")
        return _run_from(data)
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError, binascii.Error) as exc:
        raise CheckpointError(f"damaged checkpoint {path}: {exc}") from None


def _checksum(body: dict) -> str:
    """SHA-256 of the content in a canonical JSON form."""
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _encode_array(array: np.ndarray) -> dict:
    """An array as its shape and the base64 of its little-endian float64 bytes."""
    data = np.ascontiguousarray(array, dtype="<f8").tobytes()
    return {"shape": list(array.shape), "f8_base64": base64.b64encode(data).decode("ascii")}


def _decode_array(saved: dict, shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of ``_encode_array``; the array must have ``shape``."""
    if tuple(saved["shape"]) != shape:
        raise ValueError(f"array of shape {saved['shape']}, expected {list(shape)}")
    data = base64.b64decode(saved["f8_base64"], validate=True)
    if len(data) != 8 * int(np.prod(shape)):
        raise ValueError("array data has the wrong length")
    return np.frombuffer(data, dtype="<f8").reshape(shape).astype(float)


def _int(value, name: str) -> int:
    """``value`` if it is an integer >= 0."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    return value


def _run_from(data: dict) -> Run:
    """Rebuild a ``Run`` from the checkpoint content, checking that it is consistent."""
    fee, seed = _int(data["fee"], "fee"), _int(data["seed"], "seed")
    days_trained = _int(data["days_trained"], "days_trained")
    alpha, half_life, epsilon = (float.fromhex(data[k]) for k in ("alpha", "half_life", "epsilon"))
    if not (0 < alpha <= 1 and half_life > 0 and 0 <= epsilon <= 1):
        raise ValueError("alpha, half_life or epsilon is out of range")

    env = InventoryEnv(ShopParams(order_fixed_cost=fee))
    env.set_state(data["env"])
    saved_env = env.get_state()
    if saved_env["stock"] is None or saved_env["rng"] is None:
        raise ValueError("the shop was saved before it started")
    if saved_env["day"] >= env.params.horizon:
        raise ValueError("the shop was saved at the end of an episode without a reset")
    state = _int(data["state"], "state")
    if state != saved_env["stock"]:
        raise ValueError("the saved state differs from the shop's stock")

    mask = legal_mask(env.params)
    q = _decode_array(data["q"], mask.shape)
    visits = _decode_array(data["visits"], mask.shape)
    if not (np.isfinite(q[mask]).all() and np.isneginf(q[~mask]).all()):
        raise ValueError("q must be finite on legal orders and -inf elsewhere")
    if (visits < 0).any() or (visits != np.round(visits)).any() or visits[~mask].any():
        raise ValueError("visits must be counts of legal (state, order) pairs")
    if visits.sum() != days_trained:
        raise ValueError("visits do not add up to days_trained")

    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = data["agent_rng"]
    return Run(fee, seed, alpha, half_life, epsilon, q, visits, state, env, agent_rng,
               days_trained)
