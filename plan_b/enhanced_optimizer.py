"""
Enhanced MS-SAO for Multi-threshold Image Segmentation.

Extends the general-purpose MS-SAO with four problem-specific strategies
that exploit image histogram structure:

1. Histogram-guided initialization: detects valleys (natural class boundaries)
   in the gray-level histogram and seeds the initial population near these
   positions, giving a better starting point than blind random initialization.

2. Valley-jump escape operator: when stagnation is detected, replaces some
   threshold dimensions with histogram-informed positions instead of purely
   random perturbation (Levy/DE). This creates a third escape option that
   the credit-assignment system can learn to prefer when appropriate.

3. Sorted threshold repair: enforces ascending order on threshold vectors
   after every position update, eliminating the K!-fold permutation
   redundancy in the search space.

4. Greedy local refinement: at the end of each generation, the best solution
   undergoes a lightweight single-dimension perturbation search to polish
   threshold positions by small amounts (±1, ±2 gray levels).

The result is an optimizer that combines MS-SAO's adaptive escape framework
with domain knowledge specific to image segmentation.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import gamma as gamma_func
from collections import deque


# ---------------------------------------------------------------------------
# Histogram analysis utilities
# ---------------------------------------------------------------------------

def detect_histogram_features(histogram_1d, sigma=5):
    """
    Detect peaks and valleys in a gray-level histogram.

    Returns
    -------
    candidates : 1D int array
        Sorted candidate threshold positions (valleys + between-peak midpoints).
    valleys : 1D int array
        Valley positions only.
    """
    h = histogram_1d.astype(np.float64)
    smoothed = gaussian_filter1d(h, sigma=sigma)

    valleys = []
    peaks = []
    peak_threshold = smoothed.max() * 0.005

    for i in range(3, 253):
        if smoothed[i] < smoothed[i - 1] and smoothed[i] < smoothed[i + 1]:
            valleys.append(i)
        if smoothed[i] > smoothed[i - 1] and smoothed[i] > smoothed[i + 1]:
            if smoothed[i] > peak_threshold:
                peaks.append(i)

    midpoints = []
    for i in range(len(peaks) - 1):
        mid = (peaks[i] + peaks[i + 1]) // 2
        if 3 <= mid <= 252:
            midpoints.append(mid)

    combined = sorted(set(valleys + midpoints))
    combined = [c for c in combined if 3 <= c <= 252]

    if len(combined) == 0:
        combined = np.linspace(20, 235, 15).astype(int).tolist()

    return np.array(combined, dtype=int), np.array(valleys, dtype=int)


# ---------------------------------------------------------------------------
# Credit-based escape operator tracker (supports 3 operators)
# ---------------------------------------------------------------------------

class _EscapeTracker:
    def __init__(self, n_operators=3, window_size=100):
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
        probs = credits / total if total > 0 else np.ones(self.n_ops) / self.n_ops

        probs = np.maximum(probs, 0.05)
        probs /= probs.sum()
        return probs


# ---------------------------------------------------------------------------
# EnhancedMSSAO
# ---------------------------------------------------------------------------

class EnhancedMSSAO:
    """
    MS-SAO enhanced with histogram-guided strategies for image segmentation.

    Parameters
    ----------
    fitness_func : callable
    dim : int
        Number of thresholds (K).
    lb, ub : array-like
    pop_size, max_iter : int
    seed : int or None
    histogram_1d : 1D array of length 256, optional
        Normalized gray-level histogram of the image. When provided, enables
        histogram-guided initialization and valley-jump escape.
    """

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None, histogram_1d=None, use_qobl=True,
                 stag_threshold=0, max_escape_ratio=0.5,
                 use_hist_init=True, use_valley_escape=True,
                 use_sort_repair=True, use_local_refine=True,
                 sigma=5, perturbation_init=3.0, perturbation_escape=2.0):
        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.array(lb, dtype=float)
        self.ub = np.array(ub, dtype=float)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.use_qobl = use_qobl
        self.max_escape_ratio = max_escape_ratio
        self.use_hist_init = use_hist_init
        self.use_valley_escape = use_valley_escape
        self.use_sort_repair = use_sort_repair
        self.use_local_refine = use_local_refine
        self.sigma = sigma
        self.perturbation_init = perturbation_init
        self.perturbation_escape = perturbation_escape

        if stag_threshold <= 0:
            stag_threshold = max(10, max_iter // 10)
        self.stag_threshold = stag_threshold

        self.rng = np.random.default_rng(seed)

        if self.lb.ndim == 0:
            self.lb = np.full(dim, self.lb)
        if self.ub.ndim == 0:
            self.ub = np.full(dim, self.ub)

        # Histogram analysis
        self.histogram_1d = histogram_1d
        if histogram_1d is not None:
            self.candidates, self.valleys = detect_histogram_features(
                histogram_1d, sigma=self.sigma
            )
        else:
            self.candidates = np.array([], dtype=int)
            self.valleys = np.array([], dtype=int)

        n_escape_ops = 3 if use_valley_escape else 2
        self.escape_tracker = _EscapeTracker(n_operators=n_escape_ops, window_size=100)

    # ------------------------------------------------------------------
    # Repair: clip + sort (eliminates K! permutation redundancy)
    # ------------------------------------------------------------------

    def _repair(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(x, self.lb, self.ub)
        if self.use_sort_repair:
            x = np.sort(x)
        return x

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _tent_map(self, n: int, dim: int) -> np.ndarray:
        x = self.rng.uniform(0.01, 0.99, dim)
        sequences = np.zeros((n, dim))
        for i in range(n):
            x = np.where(x < 0.5, 2.0 * x, 2.0 * (1.0 - x))
            x = np.clip(x, 1e-10, 1 - 1e-10)
            sequences[i] = x
        return sequences

    def _sample_from_candidates(self) -> np.ndarray:
        """Generate one threshold vector by sampling from candidate positions."""
        K = self.dim
        cands = self.candidates

        if len(cands) >= K:
            chosen = self.rng.choice(cands, size=K, replace=False).astype(float)
        elif len(cands) > 0:
            chosen = np.zeros(K)
            n_use = min(K, len(cands))
            chosen[:n_use] = self.rng.choice(cands, size=n_use, replace=False)
            for j in range(n_use, K):
                chosen[j] = self.rng.uniform(5, 250)
        else:
            chosen = self.rng.uniform(5, 250, K)

        perturbation = self.rng.normal(0, self.perturbation_init, K)
        return np.sort(np.clip(chosen + perturbation, 0, 255))

    def _init_population(self) -> np.ndarray:
        has_candidates = len(self.candidates) > 0 and self.use_hist_init

        pool_parts = []

        # Part 1: histogram-guided (only if enabled)
        if has_candidates:
            guided = np.array([self._sample_from_candidates()
                               for _ in range(self.pop_size)])
            pool_parts.append(guided)

        # Part 2: Tent chaotic map
        chaos = self._tent_map(self.pop_size, self.dim)
        tent_pop = self.lb + chaos * (self.ub - self.lb)
        tent_pop = np.array([self._repair(t) for t in tent_pop])
        pool_parts.append(tent_pop)

        # Part 3: QOBL of Tent
        if self.use_qobl:
            center = (self.lb + self.ub) / 2.0
            rand_factor = self.rng.uniform(0, 1, tent_pop.shape)
            qobl_pop = center + rand_factor * (center - tent_pop)
            qobl_pop = np.array([self._repair(q) for q in qobl_pop])
            pool_parts.append(qobl_pop)

        pool = np.vstack(pool_parts)
        pool_fitness = np.array([self.fitness_func(ind) for ind in pool])
        selected_idx = np.argsort(pool_fitness)[:self.pop_size]
        return pool[selected_idx]

    # ------------------------------------------------------------------
    # SAO original operators (identical to base MS-SAO / SAO)
    # ------------------------------------------------------------------

    def _sao_explore(self, xi, pop, best):
        rand_idx = self.rng.integers(0, len(pop))
        M = self.rng.normal(0, 1, self.dim)
        D_s = self.rng.normal(0, 1) * (xi - pop[rand_idx])
        if self.rng.random() < 0.5:
            return xi + M * D_s
        else:
            return xi + self.rng.normal(0, 1, self.dim) * (
                best - xi * self.rng.random()
            )

    def _sao_exploit(self, xi, best, t):
        Sa = self.rng.uniform(-1, 1)
        T_dec = np.exp(-t / self.max_iter)
        if self.rng.random() < 0.5:
            return best + Sa * T_dec * (xi - best)
        else:
            return xi + T_dec * self.rng.normal(0, 1, self.dim) * (best - xi)

    # ------------------------------------------------------------------
    # Escape operators
    # ------------------------------------------------------------------

    def _escape_levy(self, xi, best):
        beta = 1.5
        sigma_u = (
            gamma_func(1 + beta) * np.sin(np.pi * beta / 2)
            / (gamma_func((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
        ) ** (1 / beta)
        u = self.rng.normal(0, sigma_u, self.dim)
        v = self.rng.normal(0, 1, self.dim)
        levy = u / (np.abs(v) ** (1 / beta))
        return xi + 0.01 * levy * (best - xi)

    def _escape_de(self, xi, pop, best):
        indices = self.rng.choice(len(pop), size=2, replace=False)
        r1, r2 = pop[indices[0]], pop[indices[1]]
        F = 0.5 + 0.3 * self.rng.random()
        return xi + F * (best - xi) + F * (r1 - r2)

    def _escape_valley(self, xi, best):
        """
        Valley-jump: replace a subset of threshold dimensions with
        histogram-informed candidate positions + small perturbation.
        """
        if len(self.candidates) == 0:
            return self._escape_levy(xi, best)

        new_x = xi.copy()
        n_replace = self.rng.integers(1, max(2, self.dim // 3 + 1))
        dims = self.rng.choice(self.dim, size=n_replace, replace=False)

        for d in dims:
            target = float(self.rng.choice(self.candidates))
            new_x[d] = target + self.rng.normal(0, self.perturbation_escape)

        return new_x

    def _apply_escape(self, action, xi, pop, best):
        if action == 0:
            return self._escape_levy(xi, best)
        elif action == 1:
            return self._escape_de(xi, pop, best)
        elif action == 2:
            return self._escape_valley(xi, best)
        else:
            raise ValueError(f"Unknown escape action {action}")

    # ------------------------------------------------------------------
    # Greedy local refinement
    # ------------------------------------------------------------------

    def _local_refine(self, x, x_fit):
        """
        Greedy single-dimension perturbation on a solution.
        Tries shifting each threshold by ±1 and ±2 gray levels;
        accepts any improving move immediately.
        """
        best_x = x.copy()
        best_f = x_fit
        for d in range(self.dim):
            for delta in [-2, -1, 1, 2]:
                trial = best_x.copy()
                trial[d] = trial[d] + delta
                trial = self._repair(trial)
                f = self.fitness_func(trial)
                if f < best_f:
                    best_x = trial
                    best_f = f
        return best_x, best_f

    # ------------------------------------------------------------------
    # Main optimization loop
    # ------------------------------------------------------------------

    def optimize(self):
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

            new_pop = pop.copy()
            iter_actions = np.full(self.pop_size, -1, dtype=int)
            escape_probs = self.escape_tracker.get_probs()

            n_escape_ops = 3 if self.use_valley_escape else 2
            for i in range(N1):
                if p_escape > 0 and self.rng.random() < p_escape:
                    action = int(self.rng.choice(n_escape_ops, p=escape_probs))
                    iter_actions[i] = action
                    new_pop[i] = self._apply_escape(
                        action, pop[i], pop, best_pos
                    )
                else:
                    new_pop[i] = self._sao_explore(pop[i], pop, best_pos)

            for i in range(N1, self.pop_size):
                new_pop[i] = self._sao_exploit(pop[i], best_pos, t)

            for i in range(self.pop_size):
                new_pop[i] = self._repair(new_pop[i])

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

            if self.use_local_refine:
                refined_pos, refined_fit = self._local_refine(best_pos, best_fit)
                if refined_fit < best_fit:
                    best_pos = refined_pos
                    best_fit = refined_fit
                    pop[cur_best_idx] = refined_pos
                    fitness[cur_best_idx] = refined_fit

            if abs(prev_best - best_fit) < 1e-15:
                stag_count += 1
            else:
                stag_count = 0
            prev_best = best_fit

            convergence.append(best_fit)

        return best_pos, best_fit, convergence


# ---------------------------------------------------------------------------
# Ablation variants (for controlled experiments)
# ---------------------------------------------------------------------------

class EMSSAO_NoHistInit(EnhancedMSSAO):
    """E-MSSAO without histogram-guided initialization."""

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None, histogram_1d=None):
        super().__init__(
            fitness_func=fitness_func, dim=dim, lb=lb, ub=ub,
            pop_size=pop_size, max_iter=max_iter, seed=seed,
            histogram_1d=histogram_1d, use_hist_init=False,
        )


class EMSSAO_NoValley(EnhancedMSSAO):
    """E-MSSAO without valley-jump escape operator."""

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None, histogram_1d=None):
        super().__init__(
            fitness_func=fitness_func, dim=dim, lb=lb, ub=ub,
            pop_size=pop_size, max_iter=max_iter, seed=seed,
            histogram_1d=histogram_1d, use_valley_escape=False,
        )


class EMSSAO_NoSort(EnhancedMSSAO):
    """E-MSSAO without sorted threshold repair."""

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None, histogram_1d=None):
        super().__init__(
            fitness_func=fitness_func, dim=dim, lb=lb, ub=ub,
            pop_size=pop_size, max_iter=max_iter, seed=seed,
            histogram_1d=histogram_1d, use_sort_repair=False,
        )


class EMSSAO_NoLocalRefine(EnhancedMSSAO):
    """E-MSSAO without greedy local refinement."""

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None, histogram_1d=None):
        super().__init__(
            fitness_func=fitness_func, dim=dim, lb=lb, ub=ub,
            pop_size=pop_size, max_iter=max_iter, seed=seed,
            histogram_1d=histogram_1d, use_local_refine=False,
        )
