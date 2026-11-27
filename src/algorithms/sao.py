"""
Snow Ablation Optimizer (SAO) - Original Algorithm
Reference: Deng L, Liu S. "Snow Ablation Optimizer: A Novel Metaheuristic
Technique for Numerical Optimization and Engineering Design Optimization."
Expert Systems with Applications, 2023.
"""

import numpy as np


class SAO:
    """Original Snow Ablation Optimizer."""

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None):
        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.array(lb) if np.isscalar(lb) else np.array(lb)
        self.ub = np.array(ub) if np.isscalar(ub) else np.array(ub)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.rng = np.random.default_rng(seed)

        if self.lb.ndim == 0:
            self.lb = np.full(dim, self.lb)
        if self.ub.ndim == 0:
            self.ub = np.full(dim, self.ub)

    def _init_population(self):
        """Random initialization."""
        pop = self.rng.uniform(0, 1, (self.pop_size, self.dim))
        pop = self.lb + pop * (self.ub - self.lb)
        return pop

    def _clip(self, x):
        return np.clip(x, self.lb, self.ub)

    def optimize(self):
        pop = self._init_population()
        fitness = np.array([self.fitness_func(ind) for ind in pop])

        best_idx = np.argmin(fitness)
        best_pos = pop[best_idx].copy()
        best_fit = fitness[best_idx]

        convergence = [best_fit]

        for t in range(1, self.max_iter + 1):
            r = t / self.max_iter  # linear ratio [0, 1]

            sorted_idx = np.argsort(fitness)
            pop = pop[sorted_idx]
            fitness = fitness[sorted_idx]

            N1 = max(1, int(self.pop_size * (1 - r)))
            N2 = self.pop_size - N1

            new_pop = pop.copy()

            # --- Phase 1: Exploration (Sublimation) ---
            for i in range(N1):
                rand_idx = self.rng.integers(0, self.pop_size)
                M = self.rng.normal(0, 1, self.dim)
                D_s = self.rng.normal(0, 1) * (pop[i] - pop[rand_idx])

                if self.rng.random() < 0.5:
                    new_pop[i] = pop[i] + M * D_s
                else:
                    new_pop[i] = pop[i] + self.rng.normal(0, 1, self.dim) * (
                        best_pos - pop[i] * self.rng.random()
                    )

            # --- Phase 2: Exploitation (Melting) ---
            for j in range(N1, self.pop_size):
                i = j
                Sa = self.rng.uniform(-1, 1)
                T_dec = np.exp(-t / self.max_iter)

                if self.rng.random() < 0.5:
                    new_pop[i] = best_pos + Sa * T_dec * (pop[i] - best_pos)
                else:
                    new_pop[i] = pop[i] + T_dec * (
                        self.rng.normal(0, 1, self.dim)
                    ) * (best_pos - pop[i])

            new_pop = self._clip(new_pop)

            new_fitness = np.array(
                [self.fitness_func(ind) for ind in new_pop]
            )

            improved = new_fitness < fitness
            pop[improved] = new_pop[improved]
            fitness[improved] = new_fitness[improved]

            cur_best_idx = np.argmin(fitness)
            if fitness[cur_best_idx] < best_fit:
                best_fit = fitness[cur_best_idx]
                best_pos = pop[cur_best_idx].copy()

            convergence.append(best_fit)

        return best_pos, best_fit, convergence
