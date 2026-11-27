"""Particle Swarm Optimization (PSO) - Kennedy & Eberhart, 1995."""

import numpy as np


class PSO:
    def __init__(self, fitness_func, dim, lb, ub, pop_size=30, max_iter=100,
                 w=0.7, c1=1.5, c2=1.5, seed=None):
        self.fitness_func = fitness_func
        self.dim = dim
        self.lb = np.full(dim, lb) if np.isscalar(lb) else np.array(lb)
        self.ub = np.full(dim, ub) if np.isscalar(ub) else np.array(ub)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.rng = np.random.default_rng(seed)

    def optimize(self):
        pos = self.lb + self.rng.uniform(0, 1, (self.pop_size, self.dim)) * (
            self.ub - self.lb
        )
        vel = self.rng.uniform(-1, 1, (self.pop_size, self.dim)) * (
            self.ub - self.lb
        ) * 0.1
        fitness = np.array([self.fitness_func(p) for p in pos])

        pbest_pos = pos.copy()
        pbest_fit = fitness.copy()

        gbest_idx = np.argmin(fitness)
        gbest_pos = pos[gbest_idx].copy()
        gbest_fit = fitness[gbest_idx]

        convergence = [gbest_fit]

        for t in range(self.max_iter):
            r1 = self.rng.uniform(0, 1, (self.pop_size, self.dim))
            r2 = self.rng.uniform(0, 1, (self.pop_size, self.dim))

            vel = (self.w * vel
                   + self.c1 * r1 * (pbest_pos - pos)
                   + self.c2 * r2 * (gbest_pos - pos))
            pos = np.clip(pos + vel, self.lb, self.ub)

            fitness = np.array([self.fitness_func(p) for p in pos])

            improved = fitness < pbest_fit
            pbest_pos[improved] = pos[improved]
            pbest_fit[improved] = fitness[improved]

            cur_best_idx = np.argmin(pbest_fit)
            if pbest_fit[cur_best_idx] < gbest_fit:
                gbest_fit = pbest_fit[cur_best_idx]
                gbest_pos = pbest_pos[cur_best_idx].copy()

            convergence.append(gbest_fit)

        return gbest_pos, gbest_fit, convergence
