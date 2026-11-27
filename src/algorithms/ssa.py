"""Sparrow Search Algorithm (SSA) - Xue & Shen, 2020."""

import numpy as np


class SSA:
    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 PD=0.2, SD=0.1, seed=None):
        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.full(dim, lb) if np.isscalar(lb) else np.array(lb)
        self.ub = np.full(dim, ub) if np.isscalar(ub) else np.array(ub)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.PD = PD   # producer proportion
        self.SD = SD    # scout proportion
        self.rng = np.random.default_rng(seed)

    def optimize(self):
        pos = self.lb + self.rng.uniform(0, 1, (self.pop_size, self.dim)) * (
            self.ub - self.lb
        )
        fitness = np.array([self.fitness_func(p) for p in pos])

        n_producers = max(1, int(self.pop_size * self.PD))
        n_scouts = max(1, int(self.pop_size * self.SD))

        best_idx = np.argmin(fitness)
        best_pos = pos[best_idx].copy()
        best_fit = fitness[best_idx]
        worst_idx = np.argmax(fitness)
        worst_fit = fitness[worst_idx]

        convergence = [best_fit]

        ST = 0.8  # safety threshold
        R2_threshold = ST

        for t in range(self.max_iter):
            sorted_idx = np.argsort(fitness)
            pos = pos[sorted_idx]
            fitness = fitness[sorted_idx]

            R2 = self.rng.random()

            # --- Producers (top individuals) ---
            for i in range(n_producers):
                if R2 < R2_threshold:
                    alpha = self.rng.uniform(0, 1)
                    pos[i] = pos[i] * np.exp(-i / (alpha * self.max_iter + 1e-10))
                else:
                    Q = self.rng.normal(0, 1, self.dim)
                    pos[i] = pos[i] + Q

            # --- Scroungers (rest) ---
            for i in range(n_producers, self.pop_size):
                if i > self.pop_size / 2:
                    Q = self.rng.normal(0, 1, self.dim)
                    pos[i] = (
                        Q * np.exp(
                            (pos[-1] - pos[i]) / (i ** 2 + 1e-10)
                        )
                    )
                else:
                    A_plus = self.rng.choice([-1, 1], self.dim)
                    A_plus = A_plus / (np.linalg.norm(A_plus) + 1e-10)
                    producer_idx = self.rng.integers(0, n_producers)
                    pos[i] = pos[producer_idx] + np.abs(
                        pos[i] - pos[producer_idx]
                    ) * np.outer(A_plus, A_plus).diagonal()

            # --- Scouts (danger awareness) ---
            scout_indices = self.rng.choice(
                self.pop_size, n_scouts, replace=False
            )
            for i in scout_indices:
                fit_i = self.fitness_func(np.clip(pos[i], self.lb, self.ub))
                if fit_i > best_fit:
                    beta = self.rng.normal(0, 1, self.dim)
                    pos[i] = best_pos + beta * np.abs(pos[i] - best_pos)
                elif fit_i == best_fit:
                    K = self.rng.uniform(-1, 1)
                    eps = 1e-10
                    pos[i] = pos[i] + K * (
                        np.abs(pos[i] - pos[-1])
                        / (fit_i - worst_fit + eps)
                    )

            pos = np.clip(pos, self.lb, self.ub)
            fitness = np.array([self.fitness_func(p) for p in pos])

            cur_best_idx = np.argmin(fitness)
            cur_worst_idx = np.argmax(fitness)
            if fitness[cur_best_idx] < best_fit:
                best_fit = fitness[cur_best_idx]
                best_pos = pos[cur_best_idx].copy()
            worst_fit = fitness[cur_worst_idx]

            convergence.append(best_fit)

        return best_pos, best_fit, convergence
