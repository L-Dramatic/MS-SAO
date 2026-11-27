"""
CEC benchmark test functions for optimizer evaluation.

13 standard functions (F1-F13) following the classical benchmark suite
used in GWO, WOA, SSA, and other seminal metaheuristic papers.

  F1-F7:   Unimodal  (convergence speed, exploitation ability)
  F8-F13:  Multimodal (local-optima avoidance, exploration ability)

Each function takes a numpy array x of shape (d,) and returns a scalar.
All functions have a global minimum of 0 (or near 0 for F12 Quartic+noise).
"""

import numpy as np
from math import pi, e, sqrt


# =========================================================================
# F1-F7: Unimodal Functions
# =========================================================================

def sphere(x):
    """F1. Separable. Global min: f(0,...,0) = 0."""
    return np.sum(x ** 2)


def schwefel_2_22(x):
    """F2. Non-separable. Global min: f(0,...,0) = 0."""
    return np.sum(np.abs(x)) + np.prod(np.abs(x))


def schwefel_1_2(x):
    """F3. Non-separable, correlated variables. Global min: f(0,...,0) = 0."""
    d = len(x)
    total = 0.0
    for i in range(d):
        inner = np.sum(x[:i + 1])
        total += inner ** 2
    return total


def schwefel_2_21(x):
    """F4. Non-smooth (minimax). Global min: f(0,...,0) = 0."""
    return np.max(np.abs(x))


def rosenbrock(x):
    """F5. Non-separable, narrow valley. Global min: f(1,...,1) = 0."""
    return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2)


def step(x):
    """F6. Discontinuous (flat regions + steps). Global min: f(0,...,0) = 0."""
    return np.sum(np.floor(x + 0.5) ** 2)


def quartic_noise(x):
    """F7. Noisy fitness landscape. Global min: f(0,...,0) ~ 0."""
    d = len(x)
    i_arr = np.arange(1, d + 1, dtype=float)
    return np.sum(i_arr * x ** 4) + np.random.random()


# =========================================================================
# F8-F13: Multimodal Functions
# =========================================================================

def rastrigin(x):
    """F8. Separable, highly deceptive. Global min: f(0,...,0) = 0."""
    d = len(x)
    return 10 * d + np.sum(x ** 2 - 10 * np.cos(2 * pi * x))


def ackley(x):
    """F9. Non-separable. Global min: f(0,...,0) = 0."""
    d = len(x)
    sum1 = np.sum(x ** 2)
    sum2 = np.sum(np.cos(2 * pi * x))
    return -20 * np.exp(-0.2 * sqrt(sum1 / d)) - np.exp(sum2 / d) + 20 + e


def griewank(x):
    """F10. Non-separable. Global min: f(0,...,0) = 0."""
    d = len(x)
    s = np.sum(x ** 2) / 4000
    p = np.prod(np.cos(x / np.sqrt(np.arange(1, d + 1))))
    return s - p + 1


def schwefel(x):
    """F11. Deceptive (global min far from local mins).
    Global min: f(420.9687,...,420.9687) = 0."""
    d = len(x)
    return 418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x))))


def levy(x):
    """F12. Non-separable. Global min: f(1,...,1) = 0."""
    w = 1 + (x - 1) / 4
    term1 = np.sin(pi * w[0]) ** 2
    term2 = np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(pi * w[:-1] + 1) ** 2))
    term3 = (w[-1] - 1) ** 2 * (1 + np.sin(2 * pi * w[-1]) ** 2)
    return term1 + term2 + term3


def _u_penalty(x, a, k, m):
    """Penalty helper for Penalized function."""
    result = np.zeros_like(x)
    mask_upper = x > a
    mask_lower = x < -a
    result[mask_upper] = k * (x[mask_upper] - a) ** m
    result[mask_lower] = k * (-x[mask_lower] - a) ** m
    return result


def penalized1(x):
    """F13. Complex multimodal with boundary penalties.
    Global min: f(−1,...,−1) = 0."""
    d = len(x)
    y = 1 + (x + 1) / 4

    term1 = 10 * np.sin(pi * y[0]) ** 2
    term2 = np.sum(
        (y[:-1] - 1) ** 2 * (1 + 10 * np.sin(pi * y[1:]) ** 2)
    )
    term3 = (y[-1] - 1) ** 2

    penalty = np.sum(_u_penalty(x, 10, 100, 4))

    return (pi / d) * (term1 + term2 + term3) + penalty


# =========================================================================
# Benchmark Suite
# =========================================================================

BENCHMARK_SUITE = {
    "F1_Sphere": {
        "func": sphere,
        "lb": -100, "ub": 100,
        "type": "unimodal",
    },
    "F2_Schwefel2.22": {
        "func": schwefel_2_22,
        "lb": -10, "ub": 10,
        "type": "unimodal",
    },
    "F3_Schwefel1.2": {
        "func": schwefel_1_2,
        "lb": -100, "ub": 100,
        "type": "unimodal",
    },
    "F4_Schwefel2.21": {
        "func": schwefel_2_21,
        "lb": -100, "ub": 100,
        "type": "unimodal",
    },
    "F5_Rosenbrock": {
        "func": rosenbrock,
        "lb": -30, "ub": 30,
        "type": "unimodal",
    },
    "F6_Step": {
        "func": step,
        "lb": -100, "ub": 100,
        "type": "unimodal",
    },
    "F7_Quartic": {
        "func": quartic_noise,
        "lb": -1.28, "ub": 1.28,
        "type": "unimodal",
    },
    "F8_Rastrigin": {
        "func": rastrigin,
        "lb": -5.12, "ub": 5.12,
        "type": "multimodal",
    },
    "F9_Ackley": {
        "func": ackley,
        "lb": -32, "ub": 32,
        "type": "multimodal",
    },
    "F10_Griewank": {
        "func": griewank,
        "lb": -600, "ub": 600,
        "type": "multimodal",
    },
    "F11_Schwefel": {
        "func": schwefel,
        "lb": -500, "ub": 500,
        "type": "multimodal",
    },
    "F12_Levy": {
        "func": levy,
        "lb": -10, "ub": 10,
        "type": "multimodal",
    },
    "F13_Penalized": {
        "func": penalized1,
        "lb": -50, "ub": 50,
        "type": "multimodal",
    },
}
