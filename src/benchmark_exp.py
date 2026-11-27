"""
Benchmark function optimization experiment.

Tests all algorithms on 13 standard benchmark functions in 30D.
F1-F7 are unimodal (convergence / exploitation),
F8-F13 are multimodal (exploration / local-optima avoidance).

Usage:
    python src/benchmark_exp.py            # full experiment
    python src/benchmark_exp.py --quick    # quick test
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
import argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.algorithms import PSO, GWO, WOA, SSA, SAO, MSSAO
from src.benchmarks import BENCHMARK_SUITE

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_config(quick=False):
    if quick:
        return dict(
            dim=10, pop_size=20, max_iter=100, n_runs=5,
            n_workers=min(8, os.cpu_count() or 4),
            results_dir=os.path.join(_BASE_DIR, "experiments", "results"),
            figures_dir=os.path.join(_BASE_DIR, "experiments", "figures"),
        )
    return dict(
        dim=30, pop_size=30, max_iter=500, n_runs=30,
        n_workers=min(16, os.cpu_count() or 4),
        results_dir=os.path.join(_BASE_DIR, "experiments", "results"),
        figures_dir=os.path.join(_BASE_DIR, "experiments", "figures"),
    )


ALGO_MAP = {
    "PSO": PSO,
    "GWO": GWO,
    "WOA": WOA,
    "SSA": SSA,
    "SAO": SAO,
    "MS-SAO": MSSAO,
}


def _run_standard(algo_class, func, dim, lb, ub, pop_size, max_iter, seed):
    """Single run of a standard optimizer on a benchmark function."""
    import torch
    torch.set_num_threads(1)

    lb_arr = np.full(dim, lb)
    ub_arr = np.full(dim, ub)
    optimizer = algo_class(
        fitness_func=func, dim=dim, lb=lb_arr, ub=ub_arr,
        pop_size=pop_size, max_iter=max_iter, seed=seed,
    )
    _, best_fit, convergence = optimizer.optimize()
    return best_fit, convergence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    config = get_config(quick=args.quick)
    mode = "QUICK TEST" if args.quick else "FULL"

    print(f"Benchmark Function Experiment — {mode}")
    print("=" * 60)
    print(f"  dim={config['dim']}, pop={config['pop_size']}, "
          f"iter={config['max_iter']}, runs={config['n_runs']}, "
          f"workers={config['n_workers']}")

    os.makedirs(config["results_dir"], exist_ok=True)
    os.makedirs(config["figures_dir"], exist_ok=True)

    algo_names = list(ALGO_MAP.keys())
    func_names = list(BENCHMARK_SUITE.keys())

    all_results = {}
    all_convergences = {}
    all_per_run_fits = {}

    for fname in func_names:
        finfo = BENCHMARK_SUITE[fname]
        func = finfo["func"]
        lb, ub = finfo["lb"], finfo["ub"]

        print(f"\n--- {fname} ({finfo['type']}) ---")
        all_results[fname] = {}
        all_convergences[fname] = {}
        all_per_run_fits[fname] = {}

        seeds = [42 + i for i in range(config["n_runs"])]

        for algo_name, algo_class in ALGO_MAP.items():
            t0 = time.time()
            results = Parallel(n_jobs=config["n_workers"])(
                delayed(_run_standard)(
                    algo_class, func, config["dim"], lb, ub,
                    config["pop_size"], config["max_iter"], s,
                )
                for s in seeds
            )
            elapsed = time.time() - t0

            fits = [r[0] for r in results]
            convs = [r[1] for r in results]
            best_idx = int(np.argmin(fits))

            all_results[fname][algo_name] = {
                "mean": np.mean(fits),
                "std": np.std(fits),
                "best": np.min(fits),
                "worst": np.max(fits),
                "median": np.median(fits),
            }
            all_convergences[fname][algo_name] = convs[best_idx]
            all_per_run_fits[fname][algo_name] = fits

            print(f"  {algo_name:10s}: {np.mean(fits):.4e} +/- {np.std(fits):.4e}  "
                  f"best={np.min(fits):.4e}  ({elapsed:.0f}s)")

    # === Save Results ===
    rows = []
    for fname in func_names:
        for algo_name in algo_names:
            r = all_results[fname][algo_name]
            rows.append({
                "Function": fname,
                "Algorithm": algo_name,
                "Mean": f"{r['mean']:.6e}",
                "Std": f"{r['std']:.6e}",
                "Best": f"{r['best']:.6e}",
                "Worst": f"{r['worst']:.6e}",
                "Median": f"{r['median']:.6e}",
            })
    df = pd.DataFrame(rows)
    csv_path = os.path.join(config["results_dir"], "benchmark_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    # === Wilcoxon Rank-Sum Tests (MS-SAO vs each other algorithm) ===
    from scipy.stats import ranksums
    print("\nWilcoxon Rank-Sum Tests (MS-SAO vs others):")
    print(f"  {'Function':22s}", end="")
    for a in algo_names:
        if a != "MS-SAO":
            print(f"  {a:>12s}", end="")
    print()

    wilcoxon_rows = []
    for fname in func_names:
        our_fits = all_per_run_fits[fname].get("MS-SAO", [])
        line = f"  {fname:22s}"
        for algo_name in algo_names:
            if algo_name == "MS-SAO":
                continue
            other_fits = all_per_run_fits[fname].get(algo_name, [])
            if len(our_fits) >= 5 and len(other_fits) >= 5:
                stat, p_val = ranksums(our_fits, other_fits)
                symbol = "+" if np.mean(our_fits) < np.mean(other_fits) else "-"
                if p_val >= 0.05:
                    symbol = "="
                line += f"  {p_val:>10.4f}{symbol:>2s}"
                wilcoxon_rows.append({
                    "Function": fname, "vs": algo_name,
                    "p_value": f"{p_val:.6f}", "result": symbol,
                })
            else:
                line += f"  {'N/A':>12s}"
        print(line)

    if wilcoxon_rows:
        wdf = pd.DataFrame(wilcoxon_rows)
        wdf.to_csv(os.path.join(config["results_dir"], "benchmark_wilcoxon.csv"),
                    index=False)
        wins = sum(1 for r in wilcoxon_rows if r["result"] == "+")
        ties = sum(1 for r in wilcoxon_rows if r["result"] == "=")
        losses = sum(1 for r in wilcoxon_rows if r["result"] == "-")
        print(f"\n  MS-SAO: {wins} wins, {ties} ties, {losses} losses")

    # === Convergence Plots ===
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import math

    n_funcs = len(func_names)
    n_cols = 4
    n_rows = math.ceil(n_funcs / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.5 * n_rows))
    axes = axes.flatten()

    for idx, fname in enumerate(func_names):
        ax = axes[idx]
        for algo_name in algo_names:
            conv = all_convergences[fname][algo_name]
            ax.plot(conv, label=algo_name, linewidth=1.2)
        ax.set_title(fname.replace("_", " "), fontsize=11)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Fitness")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right")

    for idx in range(n_funcs, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    fig_path = os.path.join(config["figures_dir"], "benchmark_convergence.png")
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {fig_path}")

    # === Summary Table (print) ===
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS SUMMARY")
    print("=" * 80)
    header = f"{'Function':22s}"
    for a in algo_names:
        header += f"  {a:>14s}"
    print(header)
    print("-" * 80)
    for fname in func_names:
        line = f"{fname:22s}"
        means = [all_results[fname][a]["mean"] for a in algo_names]
        best_mean = min(means)
        for a in algo_names:
            m = all_results[fname][a]["mean"]
            marker = " *" if m == best_mean else "  "
            line += f"  {m:>12.4e}{marker}"
        print(line)
    print("\n* = best mean for that function")

    # Count wins
    wins = {a: 0 for a in algo_names}
    for fname in func_names:
        means = {a: all_results[fname][a]["mean"] for a in algo_names}
        winner = min(means, key=means.get)
        wins[winner] += 1
    print(f"\nWins: {wins}")

    print("\n" + "=" * 60)
    print("BENCHMARK EXPERIMENT COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
