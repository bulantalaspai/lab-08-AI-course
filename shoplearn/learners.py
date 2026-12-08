"""The three learning functions from Lab 07: a Bellman backup, epsilon-greedy and a Q update."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (shape: states x actions)."""
    expected_next = (p_next @ v).T             # (actions, states) -> (states, actions): E[v(s2) | s, a]
    q = reward + gamma * expected_next         # one-step lookahead for every (s, a)
    return np.where(mask, q, -np.inf)          # orders that do not fit can never be the max


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    legal = np.flatnonzero(mask[state])                 # orders that fit at this stock
    if rng.random() < epsilon:                          # explore
        return int(rng.choice(legal))                   # uniformly among legal orders only
    return int(legal[np.argmax(q[state, legal])])       # exploit: best legal order (ties -> smaller order)


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    best_next = np.max(q[next_state, mask[next_state]])  # best legal Q of the next stock
    target = reward + gamma * best_next                  # always look ahead: no end state, only truncation
    q[state, action] += alpha * (target - q[state, action])
