"""Whale Optimization Algorithm (WOA) - Mirjalili & Lewis, 2016."""

import numpy as np


class WOA:
    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None):
        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.full(dim, lb) if np.isscalar(lb) else np.array(lb)
        self.ub = np.full(dim, ub) if np.isscalar(ub) else np.array(ub)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.rng = np.random.default_rng(seed)

    def optimize(self):
        pos = self.lb + self.rng.uniform(0, 1, (self.pop_size, self.dim)) * (
            self.ub - self.lb
        )
        fitness = np.array([self.fitness_func(p) for p in pos])

        best_idx = np.argmin(fitness)
        best_pos = pos[best_idx].copy()
        best_fit = fitness[best_idx]

        convergence = [best_fit]

        for t in range(self.max_iter):
            a = 2 - 2 * t / self.max_iter
            b_const = 1

            for i in range(self.pop_size):
                r = self.rng.random()
                A = 2 * a * self.rng.random(self.dim) - a
                C = 2 * self.rng.random(self.dim)
                l = self.rng.uniform(-1, 1)
                p = self.rng.random()

                if p < 0.5:
                    if np.linalg.norm(A) < 1:
                        D = np.abs(C * best_pos - pos[i])
                        pos[i] = best_pos - A * D
                    else:
                        rand_idx = self.rng.integers(0, self.pop_size)
                        D = np.abs(C * pos[rand_idx] - pos[i])
                        pos[i] = pos[rand_idx] - A * D
                else:
                    D = np.abs(best_pos - pos[i])
                    pos[i] = (
                        D * np.exp(b_const * l) * np.cos(2 * np.pi * l)
                        + best_pos
                    )

                pos[i] = np.clip(pos[i], self.lb, self.ub)

            fitness = np.array([self.fitness_func(p) for p in pos])

            cur_best_idx = np.argmin(fitness)
            if fitness[cur_best_idx] < best_fit:
                best_fit = fitness[cur_best_idx]
                best_pos = pos[cur_best_idx].copy()

            convergence.append(best_fit)

        return best_pos, best_fit, convergence
