"""
Equilibrium Optimizer (EO)
Reference: Faramarzi A. et al., "Equilibrium optimizer: A novel optimization
algorithm." Knowledge-Based Systems, 191, 105190, 2020.

Models dynamic mass balance on a control volume where concentration
particles converge toward an equilibrium pool of elite solutions.
"""

import numpy as np


class EO:

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None, a1=2.0, a2=1.0, GP=0.5, **kwargs):
        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.full(dim, lb) if np.isscalar(lb) else np.array(lb, dtype=float)
        self.ub = np.full(dim, ub) if np.isscalar(ub) else np.array(ub, dtype=float)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.a1 = a1
        self.a2 = a2
        self.GP = GP
        self.rng = np.random.default_rng(seed)

    def _clip(self, x):
        return np.clip(x, self.lb, self.ub)

    def _build_eq_pool(self, pop, fitness):
        """Top-4 solutions + their average → 5-member equilibrium pool."""
        sorted_idx = np.argsort(fitness)
        pool = [pop[sorted_idx[i]].copy() for i in range(min(4, self.pop_size))]
        pool_avg = np.mean(pool, axis=0)
        pool.append(pool_avg)
        return pool

    def optimize(self):
        pop = self.lb + self.rng.random((self.pop_size, self.dim)) * (self.ub - self.lb)
        fitness = np.array([self.fitness_func(x) for x in pop])

        best_idx = np.argmin(fitness)
        best_pos = pop[best_idx].copy()
        best_fit = fitness[best_idx]

        convergence = [best_fit]
        eq_pool = self._build_eq_pool(pop, fitness)

        for t in range(1, self.max_iter + 1):
            t_ratio = (1 - t / self.max_iter) ** (self.a2 * t / self.max_iter)

            for i in range(self.pop_size):
                C_eq = eq_pool[self.rng.integers(len(eq_pool))]

                lam = self.rng.random(self.dim)
                lam = np.maximum(lam, 1e-10)
                r = self.rng.random(self.dim)
                F = self.a1 * np.sign(r - 0.5) * (np.exp(-lam * t_ratio) - 1)

                r1 = self.rng.random()
                r2 = self.rng.random()
                GCP = 0.5 * r1 if r2 >= self.GP else 0.0

                G0 = GCP * (C_eq - lam * pop[i])
                G = G0 * F

                new_x = C_eq + (pop[i] - C_eq) * F + (G / lam) * (1 - F)
                new_x = self._clip(new_x)
                new_f = self.fitness_func(new_x)

                if new_f < fitness[i]:
                    pop[i] = new_x
                    fitness[i] = new_f

                    if new_f < best_fit:
                        best_pos = new_x.copy()
                        best_fit = new_f

            eq_pool = self._build_eq_pool(pop, fitness)
            convergence.append(best_fit)

        return best_pos, best_fit, convergence
