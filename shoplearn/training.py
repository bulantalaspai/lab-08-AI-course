"""Q-learning in the shop, one day at a time, holding everything needed to continue later.

The loop is the one of ``lab08_core.run_q_learning``, split so that it can stop after any day:
``new_run`` does what that function does before its loop, ``train`` runs the loop body.
"""

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass
class Run:
    """A learner in the middle of its training.

    Attributes:
        fee: Delivery fee (``ShopParams.order_fixed_cost``).
        seed: Seed of the run; it seeds the demand stream and the agent's exploration.
        alpha: Step size of a pair's first update.
        half_life: The ``n``-th update of a pair uses ``alpha / (1 + n / half_life)``.
        epsilon: Probability of a random legal order.
        q: Q table ``(states, actions)``, ``-inf`` where the order does not fit.
        visits: Number of updates of each (state, action) pair so far.
        state: Stock on the shelf this morning (the next day's state).
        env: The shop, with its demand stream and its day within the episode.
        agent_rng: The agent's own random generator (exploration).
        days_trained: Days of experience over all sessions.
    """

    fee: int
    seed: int
    alpha: float
    half_life: float
    epsilon: float
    q: np.ndarray
    visits: np.ndarray
    state: int
    env: InventoryEnv
    agent_rng: np.random.Generator
    days_trained: int = 0

    @property
    def mask(self) -> np.ndarray:
        """Legal (state, action) pairs of this shop."""
        return legal_mask(self.env.params)


def new_run(fee: int, seed: int, alpha: float = DEFAULT_ALPHA,
            half_life: float = DEFAULT_HALF_LIFE, epsilon: float = DEFAULT_EPSILON) -> Run:
    """A learner that has seen no day yet, seeded as ``run_q_learning`` seeds it."""
    env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
    env = InventoryEnv(ShopParams(order_fixed_cost=fee))
    state, _ = env.reset(seed=env_seed)
    mask = legal_mask(env.params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return Run(fee, seed, alpha, half_life, epsilon, q, np.zeros(mask.shape), state, env,
               np.random.default_rng(agent_seed))


def train(run: Run, days: int) -> None:
    """Let the learner live ``days`` more days in the shop, updating ``run`` in place."""
    mask = run.mask
    for _ in range(days):
        action = int(epsilon_greedy(run.q, run.state, run.epsilon, mask, run.agent_rng))
        next_state, reward, terminated, truncated, _ = run.env.step(action)
        step = run.alpha / (1.0 + run.visits[run.state, action] / run.half_life)
        run.visits[run.state, action] += 1
        q_update(run.q, run.state, action, reward, next_state, step, GAMMA, mask)
        run.state = next_state
        if terminated or truncated:
            run.state, _ = run.env.reset()  # seed=None keeps the demand stream going
    run.days_trained += days
