"""
Harris Hawks Optimization (HHO)
Reference: Heidari A.A. et al., "Harris hawks optimization: Algorithm and
applications." Future Generation Computer Systems, 97, 849-872, 2019.

Simulates the cooperative hunting behavior of Harris hawks with four
exploitation strategies determined by escaping energy E and jump probability r.
"""

import numpy as np
from scipy.special import gamma as gamma_func


class HHO:

    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 seed=None, **kwargs):
        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.full(dim, lb) if np.isscalar(lb) else np.array(lb, dtype=float)
        self.ub = np.full(dim, ub) if np.isscalar(ub) else np.array(ub, dtype=float)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.rng = np.random.default_rng(seed)

    def _clip(self, x):
        return np.clip(x, self.lb, self.ub)

    def _levy(self):
        beta = 1.5
        sigma_u = (
            gamma_func(1 + beta) * np.sin(np.pi * beta / 2)
            / (gamma_func((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))
        ) ** (1 / beta)
        u = self.rng.normal(0, sigma_u, self.dim)
        v = self.rng.normal(0, 1, self.dim)
        return u / (np.abs(v) ** (1 / beta))

    def optimize(self):
        pop = self.lb + self.rng.random((self.pop_size, self.dim)) * (self.ub - self.lb)
        fitness = np.array([self.fitness_func(x) for x in pop])

        best_idx = np.argmin(fitness)
        rabbit_pos = pop[best_idx].copy()
        rabbit_fit = fitness[best_idx]

        convergence = [rabbit_fit]

        for t in range(self.max_iter):
            E1 = 2 * (1 - (t + 1) / self.max_iter)

            for i in range(self.pop_size):
                E0 = 2 * self.rng.random() - 1
                E = E1 * E0

                if abs(E) >= 1:
                    # --- Exploration ---
                    q = self.rng.random()
                    if q >= 0.5:
                        rand_idx = self.rng.integers(self.pop_size)
                        X_rand = pop[rand_idx]
                        r1 = self.rng.random()
                        r2 = self.rng.random()
                        new_x = X_rand - r1 * np.abs(X_rand - 2 * r2 * pop[i])
                    else:
                        r3 = self.rng.random()
                        r4 = self.rng.random(self.dim)
                        X_mean = pop.mean(axis=0)
                        new_x = (rabbit_pos - X_mean) - r3 * (
                            self.lb + r4 * (self.ub - self.lb)
                        )
                    new_x = self._clip(new_x)
                    new_f = self.fitness_func(new_x)
                    if new_f < fitness[i]:
                        pop[i] = new_x
                        fitness[i] = new_f

                else:
                    # --- Exploitation ---
                    r = self.rng.random()
                    J = 2 * (1 - self.rng.random())

                    if r >= 0.5 and abs(E) >= 0.5:
                        # Soft besiege  Eq(4): ΔX - E|J·rabbit - X|
                        delta_x = rabbit_pos - pop[i]
                        new_x = delta_x - E * np.abs(
                            J * rabbit_pos - pop[i]
                        )
                        new_x = self._clip(new_x)
                        new_f = self.fitness_func(new_x)
                        if new_f < fitness[i]:
                            pop[i] = new_x
                            fitness[i] = new_f

                    elif r >= 0.5 and abs(E) < 0.5:
                        # Hard besiege
                        new_x = rabbit_pos - E * np.abs(
                            rabbit_pos - pop[i]
                        )
                        new_x = self._clip(new_x)
                        new_f = self.fitness_func(new_x)
                        if new_f < fitness[i]:
                            pop[i] = new_x
                            fitness[i] = new_f

                    elif r < 0.5 and abs(E) >= 0.5:
                        # Soft besiege with progressive rapid dives
                        Y = rabbit_pos - E * np.abs(
                            J * rabbit_pos - pop[i]
                        )
                        Y = self._clip(Y)
                        fY = self.fitness_func(Y)
                        if fY < fitness[i]:
                            pop[i] = Y
                            fitness[i] = fY
                        else:
                            Z = Y + self.rng.random(self.dim) * self._levy()
                            Z = self._clip(Z)
                            fZ = self.fitness_func(Z)
                            if fZ < fitness[i]:
                                pop[i] = Z
                                fitness[i] = fZ

                    else:
                        # Hard besiege with progressive rapid dives
                        X_mean = pop.mean(axis=0)
                        Y = rabbit_pos - E * np.abs(
                            J * rabbit_pos - X_mean
                        )
                        Y = self._clip(Y)
                        fY = self.fitness_func(Y)
                        if fY < fitness[i]:
                            pop[i] = Y
                            fitness[i] = fY
                        else:
                            Z = Y + self.rng.random(self.dim) * self._levy()
                            Z = self._clip(Z)
                            fZ = self.fitness_func(Z)
                            if fZ < fitness[i]:
                                pop[i] = Z
                                fitness[i] = fZ

                if fitness[i] < rabbit_fit:
                    rabbit_pos = pop[i].copy()
                    rabbit_fit = fitness[i]

            convergence.append(rabbit_fit)

        return rabbit_pos, rabbit_fit, convergence
