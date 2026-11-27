"""
Multi-threshold image segmentation experiment.

Tests all algorithms on standard test images with multiple K values.
Each configuration is run N times independently to collect statistics.

Outputs:
  - segmentation_results.csv        Summary (mean/std/best fitness, PSNR, SSIM)
  - segmentation_per_run.csv        Per-run detailed results
  - segmentation_wilcoxon.csv       Wilcoxon rank-sum tests (MS-SAO vs others)
  - segmentation_convergence.png    Convergence curves per (image, K)
  - segmentation_boxplot.png        Box plots of fitness
  - segmentation_psnr_bar.png       PSNR bar chart with error bars
  - segmentation_comparison.png     Original vs segmented images
  - segmentation_ssim_bar.png       SSIM bar chart with error bars

Usage:
    python plan_b/experiment.py            # full experiment
    python plan_b/experiment.py --quick    # quick test (~1 min)
    python plan_b/experiment.py --medium   # medium validation (~2-4 hrs)
"""

import os
import sys
import time
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

_BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_BASE_DIR))

from src.algorithms import PSO, GWO, WOA, SSA, SAO, HHO, EO, RIME
from src.algorithms.ms_sao import MSSAO
from plan_b.fitness import (
    compute_histogram, make_kapur_fitness,
    compute_2d_histogram, make_kapur_fitness_2d,
    segment_image, compute_psnr, compute_ssim,
)
from plan_b.enhanced_optimizer import EnhancedMSSAO

_IMG_DIR = Path(__file__).resolve().parent / "test_images"

ALGO_MAP = {
    "PSO": PSO,
    "GWO": GWO,
    "WOA": WOA,
    "SSA": SSA,
    "HHO": HHO,
    "EO": EO,
    "RIME": RIME,
    "SAO": SAO,
    "MS-SAO": MSSAO,
    "E-MSSAO": EnhancedMSSAO,
}


def get_config(mode="full"):
    if mode == "quick":
        return dict(
            K_values=[5, 10],
            pop_size=20, max_iter=100, n_runs=5,
            n_workers=min(8, os.cpu_count() or 4),
        )
    if mode == "medium":
        return dict(
            K_values=[5, 10, 15, 20],
            pop_size=30, max_iter=300, n_runs=10,
            n_workers=min(16, os.cpu_count() or 4),
        )
    return dict(
        K_values=[5, 10, 15, 20, 25],
        pop_size=30, max_iter=500, n_runs=30,
        n_workers=min(16, os.cpu_count() or 4),
    )


def _load_test_images():
    """Load test images from skimage builtins and local files."""
    _IMG_DIR.mkdir(parents=True, exist_ok=True)
    images = {}

    try:
        from skimage import data as skdata
        from skimage.color import rgb2gray

        builtin = {
            "Cameraman": skdata.camera,
            "Astronaut": lambda: (rgb2gray(skdata.astronaut()) * 255).astype(np.uint8),
            "Coffee": lambda: (rgb2gray(skdata.coffee()) * 255).astype(np.uint8),
            "Chelsea": lambda: (rgb2gray(skdata.chelsea()) * 255).astype(np.uint8),
            "Coins": lambda: skdata.coins(),
            "Moon": lambda: skdata.moon().astype(np.uint8),
            "HubbleDF": lambda: (rgb2gray(skdata.hubble_deep_field()) * 255).astype(np.uint8),
            "Brick": lambda: skdata.brick().astype(np.uint8),
        }
        for name, loader in builtin.items():
            try:
                img = loader()
                if img is None:
                    continue
                if img.ndim == 3:
                    img = (rgb2gray(img) * 255).astype(np.uint8)
                images[name] = img
            except Exception:
                pass
    except ImportError:
        pass

    for fpath in sorted(_IMG_DIR.glob("*")):
        if fpath.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif"):
            try:
                from PIL import Image
                img = np.array(Image.open(fpath).convert("L"))
                name = fpath.stem
                if name.lower() == "lena":
                    continue
                if name not in images:
                    images[name] = img
            except Exception:
                pass

    if not images:
        print("WARNING: No test images found. Generating synthetic images...")
        for name, seed in [("SyntheticA", 42), ("SyntheticB", 123)]:
            r = np.random.default_rng(seed)
            img = r.integers(0, 256, (256, 256), dtype=np.uint8)
            images[name] = img

    return images


def _run_single(algo_name, algo_class, hist_data, K, pop_size, max_iter, seed,
                 entropy_mode="2d", histogram_1d=None):
    """Single optimization run. Returns (best_pos, best_fit, convergence)."""
    if entropy_mode == "2d":
        fitness_func = make_kapur_fitness_2d(hist_data)
    else:
        fitness_func = make_kapur_fitness(hist_data)

    lb = np.zeros(K)
    ub = np.full(K, 255.0)

    kwargs = dict(
        fitness_func=fitness_func, dim=K, lb=lb, ub=ub,
        pop_size=pop_size, max_iter=max_iter, seed=seed,
    )
    if algo_name == "E-MSSAO" and histogram_1d is not None:
        kwargs["histogram_1d"] = histogram_1d

    optimizer = algo_class(**kwargs)
    best_pos, best_fit, convergence = optimizer.optimize()
    return best_pos, best_fit, convergence


def _save_partial(rows, results_dir):
    """Save partial results for crash recovery."""
    pd.DataFrame(rows).to_csv(
        results_dir / "segmentation_results_partial.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true")
    group.add_argument("--medium", action="store_true")
    parser.add_argument("--entropy", choices=["1d", "2d"], default="2d",
                        help="Entropy mode: 1d (histogram) or 2d (co-occurrence)")
    args = parser.parse_args()

    mode = "quick" if args.quick else ("medium" if args.medium else "full")
    config = get_config(mode)
    entropy_mode = args.entropy
    mode_label = f"{mode.upper()} [{entropy_mode.upper()} entropy]"

    results_dir = _BASE_DIR / "experiments" / "results"
    figures_dir = _BASE_DIR / "experiments" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Image Segmentation Experiment — {mode_label}")
    print("=" * 70)
    print(f"  K={config['K_values']}, pop={config['pop_size']}, "
          f"iter={config['max_iter']}, runs={config['n_runs']}, "
          f"workers={config['n_workers']}, entropy={entropy_mode}")

    images = _load_test_images()
    img_names_sorted = sorted(images.keys())
    print(f"  Loaded {len(images)} test images: {img_names_sorted}")
    print()

    algo_names = list(ALGO_MAP.keys())

    all_summary_rows = []
    all_per_run_rows = []
    all_convergence = {}
    best_segmentations = {}

    # per (image, K): { algo_name: [fitness_values] }
    fitness_by_config = {}

    for img_name in img_names_sorted:
        image = images[img_name]
        histogram_1d = compute_histogram(image)
        if entropy_mode == "2d":
            hist_data = compute_2d_histogram(image)
        else:
            hist_data = histogram_1d
        print(f"{'=' * 70}")
        print(f"Image: {img_name} ({image.shape})")

        for K in config["K_values"]:
            print(f"\n  --- K={K} thresholds ---")
            config_key = (img_name, K)
            fitness_by_config[config_key] = {}

            seeds = [42 + i for i in range(config["n_runs"])]
            best_overall_fit = float("inf")

            for algo_name in algo_names:
                algo_class = ALGO_MAP[algo_name]
                t0 = time.time()

                results = Parallel(n_jobs=config["n_workers"])(
                    delayed(_run_single)(
                        algo_name, algo_class, hist_data, K,
                        config["pop_size"], config["max_iter"], s,
                        entropy_mode, histogram_1d,
                    )
                    for s in seeds
                )
                elapsed = time.time() - t0

                fits = [r[1] for r in results]
                positions = [r[0] for r in results]
                convergences = [r[2] for r in results]

                fitness_by_config[config_key][algo_name] = fits

                mean_conv = np.mean(convergences, axis=0).tolist()
                conv_key = f"{img_name}_K{K}_{algo_name}"
                all_convergence[conv_key] = mean_conv

                best_run_idx = int(np.argmin(fits))
                best_thresh = positions[best_run_idx]

                psnr_list = []
                ssim_list = []
                for pos in positions:
                    seg_img = segment_image(image, pos)
                    psnr_list.append(compute_psnr(image, seg_img))
                    ssim_list.append(compute_ssim(image, seg_img))

                mean_fit = np.mean(fits)
                std_fit = np.std(fits)
                best_fit = np.min(fits)
                mean_psnr = np.mean(psnr_list)
                std_psnr = np.std(psnr_list)
                mean_ssim = np.mean(ssim_list)
                std_ssim = np.std(ssim_list)

                summary_row = {
                    "Image": img_name,
                    "K": K,
                    "Algorithm": algo_name,
                    "Mean_Fitness": f"{mean_fit:.6f}",
                    "Std_Fitness": f"{std_fit:.6f}",
                    "Best_Fitness": f"{best_fit:.6f}",
                    "Mean_PSNR": f"{mean_psnr:.4f}",
                    "Std_PSNR": f"{std_psnr:.4f}",
                    "Mean_SSIM": f"{mean_ssim:.6f}",
                    "Std_SSIM": f"{std_ssim:.6f}",
                    "Time_s": f"{elapsed:.1f}",
                }
                all_summary_rows.append(summary_row)

                for run_id in range(config["n_runs"]):
                    all_per_run_rows.append({
                        "Image": img_name,
                        "K": K,
                        "Algorithm": algo_name,
                        "Run": run_id + 1,
                        "Fitness": f"{fits[run_id]:.8f}",
                        "PSNR": f"{psnr_list[run_id]:.4f}",
                        "SSIM": f"{ssim_list[run_id]:.6f}",
                    })

                print(f"    {algo_name:8s}: fit={mean_fit:.4f}±{std_fit:.4f}  "
                      f"PSNR={mean_psnr:.2f}±{std_psnr:.2f}  "
                      f"SSIM={mean_ssim:.4f}  ({elapsed:.0f}s)")

                if best_fit < best_overall_fit:
                    best_overall_fit = best_fit
                    best_seg = segment_image(image, best_thresh)
                    best_segmentations[config_key] = {
                        "algo": algo_name,
                        "thresholds": best_thresh,
                        "seg_img": best_seg,
                    }

            _save_partial(all_summary_rows, results_dir)

    # === Save Results ===
    df_summary = pd.DataFrame(all_summary_rows)
    csv_path = results_dir / "segmentation_results.csv"
    df_summary.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    df_per_run = pd.DataFrame(all_per_run_rows)
    per_run_path = results_dir / "segmentation_per_run.csv"
    df_per_run.to_csv(per_run_path, index=False)
    print(f"Per-run data saved to: {per_run_path}")

    conv_path = results_dir / "segmentation_convergence.json"
    with open(conv_path, "w") as f:
        json.dump(all_convergence, f)
    print(f"Convergence data saved to: {conv_path}")

    # === Wilcoxon Tests ===
    if config["n_runs"] >= 5:
        _wilcoxon_tests(algo_names, fitness_by_config, results_dir)

    # === Friedman + Nemenyi Tests ===
    if config["n_runs"] >= 5:
        _friedman_nemenyi(algo_names, fitness_by_config, results_dir, figures_dir)

    # === Plots ===
    _plot_convergence(all_convergence, algo_names, config, figures_dir)
    _plot_boxplots(fitness_by_config, algo_names, figures_dir)
    _plot_psnr_ssim_bars(df_summary, algo_names, figures_dir)
    _plot_segmentation_comparison(images, best_segmentations, figures_dir)

    # === Final Summary ===
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    for config_key in sorted(fitness_by_config.keys()):
        img_name, K = config_key
        print(f"\n  {img_name} (K={K}):")
        print(f"    {'Algorithm':>10s}  {'Fitness':>22s}  ")
        print(f"    {'-'*38}")
        for algo_name in algo_names:
            vals = fitness_by_config[config_key][algo_name]
            print(f"    {algo_name:>10s}  "
                  f"{np.mean(vals):.6f} ± {np.std(vals):.6f}")

    partial_path = results_dir / "segmentation_results_partial.csv"
    if partial_path.exists():
        partial_path.unlink()

    print("\n" + "=" * 70)
    print("IMAGE SEGMENTATION EXPERIMENT COMPLETED!")
    print("=" * 70)


def _wilcoxon_tests(algo_names, fitness_by_config, results_dir):
    """Wilcoxon rank-sum tests for our algorithms vs all others."""
    from scipy.stats import ranksums

    our_algos = [a for a in ["E-MSSAO", "MS-SAO"] if a in algo_names]
    all_wilcoxon_rows = []

    for our_name in our_algos:
        print(f"\nWilcoxon Rank-Sum Tests ({our_name} vs others):")

        wilcoxon_rows = []
        win_count = 0
        tie_count = 0
        loss_count = 0

        for config_key in sorted(fitness_by_config.keys()):
            img_name, K = config_key
            our_fits = fitness_by_config[config_key].get(our_name, [])

            if len(our_fits) < 5:
                continue

            for algo_name in algo_names:
                if algo_name == our_name:
                    continue
                other_fits = fitness_by_config[config_key][algo_name]

                _, p_val = ranksums(our_fits, other_fits)

                if p_val >= 0.05:
                    symbol = "="
                    tie_count += 1
                elif np.mean(our_fits) < np.mean(other_fits):
                    symbol = "+"
                    win_count += 1
                else:
                    symbol = "-"
                    loss_count += 1

                row = {
                    "Our_Algo": our_name,
                    "Image": img_name,
                    "K": K,
                    "vs": algo_name,
                    "p_value": f"{p_val:.6f}",
                    "result": symbol,
                    f"{our_name}_mean": f"{np.mean(our_fits):.6f}",
                    "Other_mean": f"{np.mean(other_fits):.6f}",
                }
                wilcoxon_rows.append(row)

                print(f"  {img_name} K={K:>2d} vs {algo_name:>8s}: "
                      f"p={p_val:.4f} {symbol}")

        print(f"\n  Overall: {win_count}W / {tie_count}T / {loss_count}L "
              f"(total {win_count + tie_count + loss_count} comparisons)")
        all_wilcoxon_rows.extend(wilcoxon_rows)

    pd.DataFrame(all_wilcoxon_rows).to_csv(
        results_dir / "segmentation_wilcoxon.csv", index=False
    )


def _friedman_nemenyi(algo_names, fitness_by_config, results_dir, figures_dir):
    """
    Friedman test (global comparison) and Nemenyi post-hoc test.
    Generates a Critical Difference (CD) diagram.
    """
    from scipy.stats import friedmanchisquare, rankdata
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config_keys = sorted(fitness_by_config.keys())
    n_algos = len(algo_names)
    n_configs = len(config_keys)

    if n_configs < 3:
        print("\nFriedman test: need at least 3 configurations, skipping.")
        return

    rank_matrix = np.zeros((n_configs, n_algos))

    for j, config_key in enumerate(config_keys):
        means = [np.mean(fitness_by_config[config_key][a]) for a in algo_names]
        rank_matrix[j, :] = rankdata(means)

    avg_ranks = rank_matrix.mean(axis=0)

    groups = [rank_matrix[:, i] for i in range(n_algos)]
    try:
        stat, p_value = friedmanchisquare(*groups)
    except Exception:
        print("\nFriedman test failed, skipping.")
        return

    print(f"\nFriedman Test:")
    print(f"  Chi-square statistic = {stat:.4f}")
    print(f"  p-value = {p_value:.6f}")
    print(f"  {'SIGNIFICANT (p < 0.05) — algorithms differ' if p_value < 0.05 else 'NOT significant'}")

    print(f"\n  Average Ranks (lower = better):")
    rank_order = np.argsort(avg_ranks)
    for idx in rank_order:
        marker = " <-- BEST" if idx == rank_order[0] else ""
        print(f"    {algo_names[idx]:>10s}: {avg_ranks[idx]:.3f}{marker}")

    q_alpha_005 = {
        2: 1.960, 3: 2.394, 4: 2.639, 5: 2.807,
        6: 2.936, 7: 3.038, 8: 3.124, 9: 3.197, 10: 3.261,
    }

    q_val = q_alpha_005.get(n_algos)
    if q_val is not None and n_configs > 0:
        cd = q_val * np.sqrt(n_algos * (n_algos + 1) / (6.0 * n_configs))
        print(f"\n  Nemenyi Critical Difference (alpha=0.05): CD = {cd:.4f}")

        print(f"\n  Pairwise Nemenyi Results:")
        nemenyi_rows = []
        for i in range(n_algos):
            for j in range(i + 1, n_algos):
                diff = abs(avg_ranks[i] - avg_ranks[j])
                sig = "SIG" if diff > cd else "n.s."
                nemenyi_rows.append({
                    "Algo_A": algo_names[i], "Algo_B": algo_names[j],
                    "Rank_A": f"{avg_ranks[i]:.3f}",
                    "Rank_B": f"{avg_ranks[j]:.3f}",
                    "Diff": f"{diff:.3f}",
                    "CD": f"{cd:.3f}",
                    "Significant": sig,
                })
                print(f"    {algo_names[i]:>10s} vs {algo_names[j]:>10s}: "
                      f"diff={diff:.3f}  {'*** SIGNIFICANT' if diff > cd else ''}")

        pd.DataFrame(nemenyi_rows).to_csv(
            results_dir / "segmentation_nemenyi.csv", index=False
        )

        _plot_cd_diagram(algo_names, avg_ranks, cd, figures_dir)
    else:
        print(f"\n  Nemenyi: q-table not available for {n_algos} algorithms.")

    friedman_data = {
        "chi2": stat, "p_value": p_value,
        "avg_ranks": {algo_names[i]: float(avg_ranks[i]) for i in range(n_algos)},
    }
    import json
    with open(results_dir / "segmentation_friedman.json", "w") as f:
        json.dump(friedman_data, f, indent=2)
    print(f"  Friedman data saved to: {results_dir / 'segmentation_friedman.json'}")


def _plot_cd_diagram(algo_names, avg_ranks, cd, figures_dir):
    """Plot a Critical Difference diagram (Demsar 2006 style)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(algo_names)
    order = np.argsort(avg_ranks)
    sorted_names = [algo_names[i] for i in order]
    sorted_ranks = [avg_ranks[i] for i in order]

    fig, ax = plt.subplots(figsize=(max(8, n * 1.2), 3))
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(0, 1.4)

    ax.hlines(1.1, 0.5, n + 0.5, color="black", linewidth=1.5)
    for i in range(1, n + 1):
        ax.vlines(i, 1.05, 1.15, color="black", linewidth=1)
        ax.text(i, 1.2, str(i), ha="center", va="bottom", fontsize=9)

    half = n // 2
    for idx, (name, rank) in enumerate(zip(sorted_names, sorted_ranks)):
        if idx < half:
            y_text = 0.75 - idx * 0.12
            ax.plot([rank, rank], [1.05, y_text + 0.05], 'k-', linewidth=0.8)
            ax.text(rank - 0.05, y_text, f"{name} ({rank:.2f})",
                    ha="right", va="center", fontsize=9, fontweight="bold"
                    if name in ("E-MSSAO",) else "normal")
        else:
            y_text = 0.75 - (idx - half) * 0.12
            ax.plot([rank, rank], [1.05, y_text + 0.05], 'k-', linewidth=0.8)
            ax.text(rank + 0.05, y_text, f"({rank:.2f}) {name}",
                    ha="left", va="center", fontsize=9, fontweight="bold"
                    if name in ("E-MSSAO",) else "normal")

    cd_x_start = 0.7
    ax.hlines(1.35, cd_x_start, cd_x_start + cd, color="red", linewidth=2)
    ax.text(cd_x_start + cd / 2, 1.38, f"CD={cd:.2f}",
            ha="center", va="bottom", fontsize=9, color="red")

    cliques = []
    for i in range(n):
        for j in range(i + 1, n):
            if abs(sorted_ranks[i] - sorted_ranks[j]) < cd:
                merged = False
                for clique in cliques:
                    if i in clique or j in clique:
                        clique.add(i)
                        clique.add(j)
                        merged = True
                        break
                if not merged:
                    cliques.append({i, j})

    for k, clique in enumerate(cliques):
        members = sorted(clique)
        lo = sorted_ranks[members[0]]
        hi = sorted_ranks[members[-1]]
        y = 0.92 - k * 0.06
        ax.hlines(y, lo - 0.05, hi + 0.05, color="gray",
                  linewidth=3, alpha=0.5)

    ax.set_xlabel("Average Rank", fontsize=10)
    ax.set_title("Critical Difference Diagram — Nemenyi Test (α=0.05)",
                 fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])

    plt.tight_layout()
    fig_path = figures_dir / "segmentation_cd_diagram.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  CD diagram saved to: {fig_path}")


def _plot_convergence(all_convergence, algo_names, config, figures_dir):
    """Plot mean convergence curves per (image, K)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_names = set()
    K_values = set()
    for key in all_convergence:
        parts = key.rsplit("_", 1)
        algo = parts[1]
        prefix = parts[0]
        img_k_parts = prefix.rsplit("_K", 1)
        img_names.add(img_k_parts[0])
        K_values.add(int(img_k_parts[1]))

    img_names = sorted(img_names)
    K_values = sorted(K_values)
    colors = ['#4e79a7', '#f28e2b', '#59a14f', '#e15759', '#76b7b2',
              '#edc949', '#af7aa1', '#e74c3c', '#9c27b0', '#1b9e77']
    markers = ['o', 's', '^', 'D', 'v', '*', 'P', 'X', 'h', 'd']

    n_rows = len(img_names)
    n_cols = len(K_values)
    if n_rows == 0 or n_cols == 0:
        return

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows),
                             squeeze=False)

    for row, img_name in enumerate(img_names):
        for col, K in enumerate(K_values):
            ax = axes[row][col]
            for i, algo_name in enumerate(algo_names):
                conv_key = f"{img_name}_K{K}_{algo_name}"
                if conv_key not in all_convergence:
                    continue
                conv = all_convergence[conv_key]
                iters = range(1, len(conv) + 1)
                step = max(1, len(conv) // 10)
                ax.plot(iters, conv,
                        color=colors[i % len(colors)],
                        label=algo_name, linewidth=1.2,
                        marker=markers[i % len(markers)],
                        markevery=step, markersize=4)

            ax.set_xlabel("Iteration")
            ax.set_ylabel("Fitness (negative entropy)")
            ax.set_title(f"{img_name} (K={K})")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="upper right")

    plt.suptitle("Convergence Curves — Multi-threshold Image Segmentation",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    fig_path = figures_dir / "segmentation_convergence.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {fig_path}")


def _plot_boxplots(fitness_by_config, algo_names, figures_dir):
    """Box plots of fitness distribution per (image, K)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config_keys = sorted(fitness_by_config.keys())
    n_plots = len(config_keys)
    if n_plots == 0:
        return

    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    colors = ['#4e79a7', '#f28e2b', '#59a14f', '#e15759', '#76b7b2',
              '#edc949', '#af7aa1', '#e74c3c', '#9c27b0', '#1b9e77']

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows),
                             squeeze=False)

    for idx, config_key in enumerate(config_keys):
        row, col = divmod(idx, n_cols)
        ax = axes[row][col]
        img_name, K = config_key

        data = [fitness_by_config[config_key][a] for a in algo_names]
        bp = ax.boxplot(data, tick_labels=algo_names, patch_artist=True)
        for patch, color in zip(bp["boxes"], colors[:len(algo_names)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_ylabel("Fitness")
        ax.set_title(f"{img_name} (K={K})")
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=30, labelsize=8)

    for idx in range(n_plots, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].set_visible(False)

    plt.suptitle("Fitness Distribution — Multi-threshold Image Segmentation",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    fig_path = figures_dir / "segmentation_boxplot.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {fig_path}")


def _plot_psnr_ssim_bars(df_summary, algo_names, figures_dir):
    """Bar charts of mean PSNR and SSIM with error bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ['#4e79a7', '#f28e2b', '#59a14f', '#e15759', '#76b7b2',
              '#edc949', '#af7aa1', '#e74c3c', '#9c27b0', '#1b9e77']
    K_values = sorted(df_summary["K"].unique())
    img_names = sorted(df_summary["Image"].unique())

    for metric, std_col, ylabel, fname in [
        ("Mean_PSNR", "Std_PSNR", "PSNR (dB)", "segmentation_psnr_bar.png"),
        ("Mean_SSIM", "Std_SSIM", "SSIM", "segmentation_ssim_bar.png"),
    ]:
        for K in K_values:
            subset = df_summary[df_summary["K"] == K]
            n_imgs = len(img_names)
            if n_imgs == 0:
                continue

            fig, axes = plt.subplots(1, n_imgs,
                                     figsize=(max(6, 3 * n_imgs), 5),
                                     squeeze=False)

            for col_idx, img_name in enumerate(img_names):
                ax = axes[0][col_idx]
                img_data = subset[subset["Image"] == img_name]

                means = []
                stds = []
                labels = []
                for a in algo_names:
                    row = img_data[img_data["Algorithm"] == a]
                    if len(row) == 0:
                        continue
                    means.append(float(row[metric].values[0]))
                    stds.append(float(row[std_col].values[0]))
                    labels.append(a)

                x = range(len(labels))
                bars = ax.bar(x, means, yerr=stds,
                              color=colors[:len(labels)], capsize=4,
                              edgecolor="black", linewidth=0.6)
                ax.set_xticks(list(x))
                ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
                ax.set_ylabel(ylabel)
                ax.set_title(f"{img_name} (K={K})")
                ax.grid(axis="y", alpha=0.3)

                for bar, val in zip(bars, means):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.01 * bar.get_height(),
                            f"{val:.2f}", ha="center", va="bottom", fontsize=6)

            plt.tight_layout()
            fig_path = figures_dir / f"{fname.replace('.png', '')}_K{K}.png"
            plt.savefig(fig_path, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"Figure saved: {fig_path}")


def _plot_segmentation_comparison(images, best_segmentations, figures_dir):
    """Side-by-side original vs best segmented images."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_show = min(6, len(best_segmentations))
    if n_show == 0:
        return

    keys = list(best_segmentations.keys())[:n_show]
    fig, axes = plt.subplots(n_show, 2, figsize=(10, 3.5 * n_show))
    if n_show == 1:
        axes = axes.reshape(1, -1)

    for idx, key in enumerate(keys):
        img_name, K = key
        info = best_segmentations[key]

        axes[idx, 0].imshow(images[img_name], cmap="gray")
        axes[idx, 0].set_title(f"{img_name} — Original")
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(info["seg_img"], cmap="gray")
        axes[idx, 1].set_title(f"K={K}, Best: {info['algo']}")
        axes[idx, 1].axis("off")

    plt.suptitle("Original vs Segmented Images", fontsize=14, y=1.01)
    plt.tight_layout()
    fig_path = figures_dir / "segmentation_comparison.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {fig_path}")


if __name__ == "__main__":
    main()
