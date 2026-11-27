"""
RIME Optimization Algorithm
Reference: Su H. et al., "RIME: A physics-based optimization."
Neurocomputing, 532, 183-214, 2023.

Simulates the rime-ice formation process with two complementary strategies:
  1. Soft-rime search: perturbs solutions around the best using an oscillating
     RimeFactor and a random value within bounds.
  2. Hard-rime puncture: copies best-solution dimensions based on a
     normalized-fitness probability.

Implementation follows the mealpy library (authoritative Python re-implementation)
for the normfit computation (L2-norm normalization), while core equations match
the authors' official MATLAB source.
"""

import numpy as np


class RIME:

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None, w=5, **kwargs):
        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.full(dim, lb) if np.isscalar(lb) else np.array(lb, dtype=float)
        self.ub = np.full(dim, ub) if np.isscalar(ub) else np.array(ub, dtype=float)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.w = w
        self.rng = np.random.default_rng(seed)

    def _clip(self, x):
        return np.clip(x, self.lb, self.ub)

    def optimize(self):
        pop = self.lb + self.rng.random((self.pop_size, self.dim)) * (self.ub - self.lb)
        fitness = np.array([self.fitness_func(x) for x in pop])

        best_idx = np.argmin(fitness)
        best_pos = pop[best_idx].copy()
        best_fit = fitness[best_idx]

        convergence = [best_fit]

        for t in range(1, self.max_iter + 1):
            rime_factor = (
                (self.rng.random() - 0.5) * 2
                * np.cos(np.pi * t / (self.max_iter / 10))
                * (1 - np.round(t * self.w / self.max_iter) / self.w)
            )
            E = np.sqrt(t / self.max_iter)

            fits_norm_denom = np.linalg.norm(fitness) + 1e-30
            fits_norm = fitness / fits_norm_denom

            for i in range(self.pop_size):
                new_x = pop[i].copy()

                for d in range(self.dim):
                    # Soft-rime search
                    if self.rng.random() < E:
                        rand_in_bounds = (
                            self.lb[d]
                            + self.rng.random() * (self.ub[d] - self.lb[d])
                        )
                        new_x[d] = best_pos[d] + rime_factor * rand_in_bounds

                    # Hard-rime puncture
                    if self.rng.random() < fits_norm[i]:
                        new_x[d] = best_pos[d]

                new_x = self._clip(new_x)
                new_f = self.fitness_func(new_x)

                if new_f < fitness[i]:
                    pop[i] = new_x
                    fitness[i] = new_f

                    if new_f < best_fit:
                        best_pos = new_x.copy()
                        best_fit = new_f

            convergence.append(best_fit)

        return best_pos, best_fit, convergence
