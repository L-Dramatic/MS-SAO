"""Grey Wolf Optimizer (GWO) - Mirjalili et al., 2014."""

import numpy as np


class GWO:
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

        sorted_idx = np.argsort(fitness)
        alpha_pos, beta_pos, delta_pos = (
            pos[sorted_idx[0]].copy(),
            pos[sorted_idx[1]].copy(),
            pos[sorted_idx[2]].copy(),
        )
        alpha_fit = fitness[sorted_idx[0]]

        convergence = [alpha_fit]

        for t in range(self.max_iter):
            a = 2 - 2 * t / self.max_iter

            for i in range(self.pop_size):
                for leader in [alpha_pos, beta_pos, delta_pos]:
                    r1 = self.rng.uniform(0, 1, self.dim)
                    r2 = self.rng.uniform(0, 1, self.dim)
                    A = 2 * a * r1 - a
                    C = 2 * r2

                if True:  # vectorized update
                    r1 = self.rng.uniform(0, 1, (3, self.dim))
                    r2 = self.rng.uniform(0, 1, (3, self.dim))
                    A = 2 * a * r1 - a
                    C = 2 * r2

                    D_alpha = np.abs(C[0] * alpha_pos - pos[i])
                    D_beta = np.abs(C[1] * beta_pos - pos[i])
                    D_delta = np.abs(C[2] * delta_pos - pos[i])

                    X1 = alpha_pos - A[0] * D_alpha
                    X2 = beta_pos - A[1] * D_beta
                    X3 = delta_pos - A[2] * D_delta

                    pos[i] = np.clip((X1 + X2 + X3) / 3, self.lb, self.ub)

            fitness = np.array([self.fitness_func(p) for p in pos])

            sorted_idx = np.argsort(fitness)
            if fitness[sorted_idx[0]] < alpha_fit:
                alpha_pos = pos[sorted_idx[0]].copy()
                alpha_fit = fitness[sorted_idx[0]]
            beta_pos = pos[sorted_idx[1]].copy()
            delta_pos = pos[sorted_idx[2]].copy()

            convergence.append(alpha_fit)

        return alpha_pos, alpha_fit, convergence
