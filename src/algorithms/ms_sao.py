"""
Multi-Strategy Enhanced Snow Ablation Optimizer (MS-SAO).

Core design: preserve SAO's original operators as the default behavior,
and only activate alternative search operators when the algorithm detects
stagnation. This guarantees no performance degradation on easy problems
while enabling escape from local optima on hard problems.

Enhancements over original SAO:
  1. Tent chaotic map + Quasi-Opposition-Based Learning (QOBL) initialization
  2. Stagnation-triggered adaptive escape mechanism:
     - When global best stagnates for K iterations, a fraction of exploration
       individuals switch from Gaussian to alternative operators
     - The fraction grows proportionally with stagnation duration
  3. Sliding-window credit assignment selects the best escape operator:
     - Levy flight (heavy-tailed jumps)
     - DE/current-to-best mutation (population-guided exploration)
  4. Exploitation phase is identical to original SAO
"""

import numpy as np
from scipy.special import gamma as gamma_func
from typing import Optional, List, Tuple, Dict
from collections import deque

OPERATOR_NAMES = ["Levy", "DE_mutation"]


class _EscapeTracker:
    """Credit tracker for escape operators only (Levy and DE)."""

    def __init__(self, n_operators: int = 2, window_size: int = 100):
        self.n_ops = n_operators
        self.window_size = window_size
        self.history: deque = deque(maxlen=window_size)

    def record(self, operator_id: int, improvement: float):
        self.history.append((operator_id, improvement))

    def get_probs(self) -> np.ndarray:
        if len(self.history) < self.n_ops:
            return np.ones(self.n_ops) / self.n_ops

        total_improv = np.zeros(self.n_ops)
        counts = np.zeros(self.n_ops)

        for op_id, improv in self.history:
            counts[op_id] += 1
            if improv > 0:
                total_improv[op_id] += improv

        credits = np.zeros(self.n_ops)
        for k in range(self.n_ops):
            if counts[k] > 0:
                credits[k] = total_improv[k] / counts[k]

        total = credits.sum()
        if total > 0:
            probs = credits / total
        else:
            probs = np.ones(self.n_ops) / self.n_ops

        probs = np.maximum(probs, 0.1)
        probs /= probs.sum()
        return probs


class MSSAO:
    """
    Multi-Strategy Enhanced Snow Ablation Optimizer.

    Uses SAO's original operators as default, activating alternative
    escape operators only during detected stagnation periods.

    Parameters
    ----------
    fitness_func : callable
        Objective function to minimize.
    dim : int
        Dimensionality of the search space.
    lb, ub : array-like
        Lower and upper bounds.
    pop_size : int
        Population size.
    max_iter : int
        Maximum iterations.
    use_qobl : bool
        Whether to use Tent-QOBL initialization.
    stag_threshold : int
        Iterations without improvement before escape activates.
        Default: max(10, max_iter // 10).
    max_escape_ratio : float
        Maximum fraction of exploration individuals using escape operators.
    seed : int or None
        Random seed.
    """

    def __init__(
        self,
        fitness_func,
        dim: int,
        lb,
        ub,
        pop_size: int = 30,
        max_iter: int = 100,
        use_qobl: bool = True,
        stag_threshold: int = 0,
        max_escape_ratio: float = 0.5,
        seed: Optional[int] = None,
    ):
        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.array(lb, dtype=float)
        self.ub = np.array(ub, dtype=float)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.use_qobl = use_qobl
        self.max_escape_ratio = max_escape_ratio

        if stag_threshold <= 0:
            stag_threshold = max(10, max_iter // 10)
        self.stag_threshold = stag_threshold

        self.rng = np.random.default_rng(seed)

        if self.lb.ndim == 0:
            self.lb = np.full(dim, self.lb)
        if self.ub.ndim == 0:
            self.ub = np.full(dim, self.ub)

        self.escape_tracker = _EscapeTracker(n_operators=2, window_size=100)

        self.strategy_history: List[np.ndarray] = []
        self.escape_prob_history: List[float] = []
        self.stag_history: List[int] = []

    # =========================================================================
    # Initialization
    # =========================================================================

    def _tent_map(self, n: int, dim: int) -> np.ndarray:
        x = self.rng.uniform(0.01, 0.99, dim)
        sequences = np.zeros((n, dim))
        for i in range(n):
            x = np.where(x < 0.5, 2.0 * x, 2.0 * (1.0 - x))
            x = np.clip(x, 1e-10, 1 - 1e-10)
            sequences[i] = x
        return sequences

    def _init_population(self) -> np.ndarray:
        chaos = self._tent_map(self.pop_size, self.dim)
        pop1 = self.lb + chaos * (self.ub - self.lb)

        if not self.use_qobl:
            return pop1

        center = (self.lb + self.ub) / 2.0
        rand_factor = self.rng.uniform(0, 1, pop1.shape)
        pop2 = center + rand_factor * (center - pop1)
        pop2 = np.clip(pop2, self.lb, self.ub)

        combined = np.vstack([pop1, pop2])
        combined_fitness = np.array(
            [self.fitness_func(ind) for ind in combined]
        )
        selected_idx = np.argsort(combined_fitness)[:self.pop_size]
        return combined[selected_idx]

    # =========================================================================
    # SAO Original Operators (default behavior)
    # =========================================================================

    def _sao_explore(self, xi: np.ndarray, pop: np.ndarray,
                     best: np.ndarray) -> np.ndarray:
        rand_idx = self.rng.integers(0, len(pop))
        M = self.rng.normal(0, 1, self.dim)
        D_s = self.rng.normal(0, 1) * (xi - pop[rand_idx])

        if self.rng.random() < 0.5:
            new_x = xi + M * D_s
        else:
            new_x = xi + self.rng.normal(0, 1, self.dim) * (
                best - xi * self.rng.random()
            )
        return new_x

    def _sao_exploit(self, xi: np.ndarray, best: np.ndarray,
                     t: int) -> np.ndarray:
        Sa = self.rng.uniform(-1, 1)
        T_dec = np.exp(-t / self.max_iter)

        if self.rng.random() < 0.5:
            new_x = best + Sa * T_dec * (xi - best)
        else:
            new_x = xi + T_dec * self.rng.normal(0, 1, self.dim) * (best - xi)
        return new_x

    # =========================================================================
    # Escape Operators (activated only during stagnation)
    # =========================================================================

    def _escape_levy(self, xi: np.ndarray, best: np.ndarray) -> np.ndarray:
        beta = 1.5
        sigma_u = (
            gamma_func(1 + beta) * np.sin(np.pi * beta / 2)
            / (gamma_func((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
        ) ** (1 / beta)

        u = self.rng.normal(0, sigma_u, self.dim)
        v = self.rng.normal(0, 1, self.dim)
        levy = u / (np.abs(v) ** (1 / beta))

        new_x = xi + 0.01 * levy * (best - xi)
        return new_x

    def _escape_de(self, xi: np.ndarray, pop: np.ndarray,
                   best: np.ndarray) -> np.ndarray:
        indices = self.rng.choice(len(pop), size=2, replace=False)
        r1, r2 = pop[indices[0]], pop[indices[1]]
        F = 0.5 + 0.3 * self.rng.random()
        new_x = xi + F * (best - xi) + F * (r1 - r2)
        return new_x

    def _apply_escape(self, action: int, xi: np.ndarray,
                      pop: np.ndarray, best: np.ndarray) -> np.ndarray:
        if action == 0:
            return self._escape_levy(xi, best)
        elif action == 1:
            return self._escape_de(xi, pop, best)
        else:
            raise ValueError(f"Unknown escape action {action}")

    # =========================================================================
    # Main Optimization Loop
    # =========================================================================

    def optimize(self) -> Tuple[np.ndarray, float, List[float]]:
        pop = self._init_population()
        fitness = np.array([self.fitness_func(ind) for ind in pop])

        best_idx = np.argmin(fitness)
        best_pos = pop[best_idx].copy()
        best_fit = fitness[best_idx]

        convergence = [best_fit]
        stag_count = 0
        prev_best = best_fit

        for t in range(1, self.max_iter + 1):
            r = t / self.max_iter

            sorted_idx = np.argsort(fitness)
            pop = pop[sorted_idx]
            fitness = fitness[sorted_idx]

            N1 = max(1, int(self.pop_size * (1 - r)))

            p_escape = 0.0
            if stag_count >= self.stag_threshold:
                overflow = stag_count - self.stag_threshold
                p_escape = min(
                    self.max_escape_ratio,
                    overflow / max(1, self.stag_threshold),
                )

            self.escape_prob_history.append(p_escape)
            self.stag_history.append(stag_count)

            # -1 = SAO default, 0 = Levy escape, 1 = DE escape
            iter_actions = np.full(self.pop_size, -1, dtype=int)
            new_pop = pop.copy()

            escape_probs = self.escape_tracker.get_probs()

            for i in range(N1):
                if p_escape > 0 and self.rng.random() < p_escape:
                    action = int(self.rng.choice(2, p=escape_probs))
                    iter_actions[i] = action
                    new_pop[i] = self._apply_escape(
                        action, pop[i], pop, best_pos
                    )
                else:
                    new_pop[i] = self._sao_explore(pop[i], pop, best_pos)

            for i in range(N1, self.pop_size):
                new_pop[i] = self._sao_exploit(pop[i], best_pos, t)

            new_pop = np.clip(new_pop, self.lb, self.ub)
            new_fitness = np.array(
                [self.fitness_func(ind) for ind in new_pop]
            )

            for i in range(self.pop_size):
                improvement = float(fitness[i] - new_fitness[i])
                if new_fitness[i] < fitness[i]:
                    pop[i] = new_pop[i]
                    fitness[i] = new_fitness[i]

                if iter_actions[i] >= 0:
                    self.escape_tracker.record(
                        iter_actions[i], max(0.0, improvement)
                    )

            cur_best_idx = np.argmin(fitness)
            if fitness[cur_best_idx] < best_fit:
                best_fit = fitness[cur_best_idx]
                best_pos = pop[cur_best_idx].copy()

            if abs(prev_best - best_fit) < 1e-15:
                stag_count += 1
            else:
                stag_count = 0
            prev_best = best_fit

            self.strategy_history.append(iter_actions.copy())
            convergence.append(best_fit)

        return best_pos, best_fit, convergence

    def get_info(self) -> Dict:
        return {
            "strategy_history": np.array(self.strategy_history) if self.strategy_history else np.array([]),
            "escape_prob_history": np.array(self.escape_prob_history),
            "stag_history": np.array(self.stag_history),
            "operator_names": ["SAO_default"] + OPERATOR_NAMES,
        }


class FixedStrategyMSSAO:
    """MS-SAO with a single fixed escape operator. Ablation."""

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 fixed_action: int = 0, use_qobl: bool = True, seed=None):
        self._inner = MSSAO(
            fitness_func=fitness_func, dim=dim, lb=lb, ub=ub,
            pop_size=pop_size, max_iter=max_iter,
            use_qobl=use_qobl, seed=seed,
        )
        self._inner.escape_tracker.get_probs = lambda: (
            np.array([1.0 if i == fixed_action else 0.0 for i in range(2)])
        )

    def optimize(self):
        return self._inner.optimize()


class RandomStrategyMSSAO:
    """MS-SAO with random escape operator selection. Ablation."""

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 use_qobl: bool = True, seed=None):
        self._inner = MSSAO(
            fitness_func=fitness_func, dim=dim, lb=lb, ub=ub,
            pop_size=pop_size, max_iter=max_iter,
            use_qobl=use_qobl, seed=seed,
        )
        self._inner.escape_tracker.get_probs = lambda: np.array([0.5, 0.5])

    def optimize(self):
        return self._inner.optimize()


class MSSAO_NoQOBL:
    """MS-SAO without QOBL initialization. Ablation."""

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None):
        self._inner = MSSAO(
            fitness_func=fitness_func, dim=dim, lb=lb, ub=ub,
            pop_size=pop_size, max_iter=max_iter,
            use_qobl=False, seed=seed,
        )

    def optimize(self):
        return self._inner.optimize()
