"""
Ablation study for E-MSSAO.

Tests the contribution of each component by removing them one at a time:
  - E-MSSAO (full):       hist_init + valley_escape + sort_repair + local_refine
  - w/o Hist Init:         --------   valley_escape + sort_repair + local_refine
  - w/o Valley Escape:    hist_init   -------------- + sort_repair + local_refine
  - w/o Sort Repair:      hist_init + valley_escape   ----------- + local_refine
  - w/o Local Refine:     hist_init + valley_escape + sort_repair   -----------
  - MS-SAO (baseline):    --------   -------------- + -----------   -----------

Usage:
    python plan_b/ablation_experiment.py               # medium config
    python plan_b/ablation_experiment.py --quick        # quick test
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

_BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_BASE_DIR))

from src.algorithms.ms_sao import MSSAO
from plan_b.fitness import (
    compute_histogram, compute_2d_histogram,
    make_kapur_fitness_2d, segment_image,
    compute_psnr, compute_ssim,
)
from plan_b.enhanced_optimizer import (
    EnhancedMSSAO, EMSSAO_NoHistInit, EMSSAO_NoValley, EMSSAO_NoSort,
    EMSSAO_NoLocalRefine,
)

_IMG_DIR = Path(__file__).resolve().parent / "test_images"

ABLATION_ALGOS = {
    "MS-SAO": MSSAO,
    "w/o HistInit": EMSSAO_NoHistInit,
    "w/o Valley": EMSSAO_NoValley,
    "w/o Sort": EMSSAO_NoSort,
    "w/o LocalRef": EMSSAO_NoLocalRefine,
    "E-MSSAO": EnhancedMSSAO,
}

NEEDS_HISTOGRAM = {"w/o HistInit", "w/o Valley", "w/o Sort", "w/o LocalRef", "E-MSSAO"}


def get_config(mode="medium"):
    if mode == "quick":
        return dict(
            K_values=[5, 10, 15, 20],
            pop_size=20, max_iter=100, n_runs=5,
            n_workers=min(8, os.cpu_count() or 4),
        )
    return dict(
        K_values=[5, 10, 15, 20, 25],
        pop_size=30, max_iter=300, n_runs=10,
        n_workers=min(16, os.cpu_count() or 4),
    )


def _load_test_images():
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
                if img is not None:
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
    return images


def _run_single(algo_name, algo_class, hist_2d, K, pop_size, max_iter, seed,
                histogram_1d=None):
    fitness_func = make_kapur_fitness_2d(hist_2d)
    lb = np.zeros(K)
    ub = np.full(K, 255.0)

    kwargs = dict(
        fitness_func=fitness_func, dim=K, lb=lb, ub=ub,
        pop_size=pop_size, max_iter=max_iter, seed=seed,
    )
    if algo_name in NEEDS_HISTOGRAM and histogram_1d is not None:
        kwargs["histogram_1d"] = histogram_1d

    optimizer = algo_class(**kwargs)
    best_pos, best_fit, convergence = optimizer.optimize()
    return best_pos, best_fit, convergence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    mode = "quick" if args.quick else "medium"
    config = get_config(mode)

    results_dir = _BASE_DIR / "experiments" / "results"
    figures_dir = _BASE_DIR / "experiments" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Ablation Study — {mode.upper()} [2D entropy]")
    print("=" * 70)
    print(f"  K={config['K_values']}, pop={config['pop_size']}, "
          f"iter={config['max_iter']}, runs={config['n_runs']}, "
          f"workers={config['n_workers']}")

    images = _load_test_images()
    img_names = sorted(images.keys())
    print(f"  Loaded {len(images)} test images: {img_names}\n")

    algo_names = list(ABLATION_ALGOS.keys())

    all_rows = []
    all_per_run = []
    fitness_by_config = {}

    for img_name in img_names:
        image = images[img_name]
        histogram_1d = compute_histogram(image)
        hist_2d = compute_2d_histogram(image)
        print(f"{'=' * 70}")
        print(f"Image: {img_name} ({image.shape})")

        for K in config["K_values"]:
            print(f"\n  --- K={K} thresholds ---")
            config_key = (img_name, K)
            fitness_by_config[config_key] = {}
            seeds = [42 + i for i in range(config["n_runs"])]

            for algo_name in algo_names:
                algo_class = ABLATION_ALGOS[algo_name]
                t0 = time.time()

                results = Parallel(n_jobs=config["n_workers"])(
                    delayed(_run_single)(
                        algo_name, algo_class, hist_2d, K,
                        config["pop_size"], config["max_iter"], s,
                        histogram_1d,
                    )
                    for s in seeds
                )
                elapsed = time.time() - t0

                fits = [r[1] for r in results]
                positions = [r[0] for r in results]
                fitness_by_config[config_key][algo_name] = fits

                psnr_list = []
                ssim_list = []
                for pos in positions:
                    seg = segment_image(image, pos)
                    psnr_list.append(compute_psnr(image, seg))
                    ssim_list.append(compute_ssim(image, seg))

                mean_fit = np.mean(fits)
                std_fit = np.std(fits)

                all_rows.append({
                    "Image": img_name, "K": K, "Algorithm": algo_name,
                    "Mean_Fitness": f"{mean_fit:.6f}",
                    "Std_Fitness": f"{std_fit:.6f}",
                    "Best_Fitness": f"{np.min(fits):.6f}",
                    "Mean_PSNR": f"{np.mean(psnr_list):.4f}",
                    "Mean_SSIM": f"{np.mean(ssim_list):.6f}",
                    "Time_s": f"{elapsed:.1f}",
                })

                for run_id in range(config["n_runs"]):
                    all_per_run.append({
                        "Image": img_name, "K": K, "Algorithm": algo_name,
                        "Run": run_id + 1,
                        "Fitness": f"{fits[run_id]:.8f}",
                    })

                print(f"    {algo_name:15s}: fit={mean_fit:.4f}±{std_fit:.4f}  "
                      f"PSNR={np.mean(psnr_list):.2f}  "
                      f"SSIM={np.mean(ssim_list):.4f}  ({elapsed:.0f}s)")

    # --- Save results ---
    df = pd.DataFrame(all_rows)
    df.to_csv(results_dir / "ablation_results.csv", index=False)
    print(f"\nResults saved to: {results_dir / 'ablation_results.csv'}")

    df_per_run = pd.DataFrame(all_per_run)
    df_per_run.to_csv(results_dir / "ablation_per_run.csv", index=False)

    # --- Wilcoxon: E-MSSAO vs each ablation variant ---
    _ablation_wilcoxon(algo_names, fitness_by_config, results_dir)

    # --- Component contribution summary ---
    _component_contribution(algo_names, fitness_by_config)

    # --- Plot ---
    _plot_ablation_heatmap(fitness_by_config, algo_names, figures_dir)

    print("\n" + "=" * 70)
    print("ABLATION STUDY COMPLETED!")
    print("=" * 70)


def _ablation_wilcoxon(algo_names, fitness_by_config, results_dir):
    from scipy.stats import ranksums

    print("\nWilcoxon Rank-Sum Tests (E-MSSAO vs ablation variants):")

    rows = []
    wins, ties, losses = {}, {}, {}
    for a in algo_names:
        if a == "E-MSSAO":
            continue
        wins[a] = ties[a] = losses[a] = 0

    for config_key in sorted(fitness_by_config.keys()):
        img_name, K = config_key
        full_fits = fitness_by_config[config_key].get("E-MSSAO", [])
        if len(full_fits) < 5:
            continue

        for algo_name in algo_names:
            if algo_name == "E-MSSAO":
                continue
            other_fits = fitness_by_config[config_key][algo_name]
            _, p_val = ranksums(full_fits, other_fits)

            if p_val >= 0.05:
                symbol = "="
                ties[algo_name] += 1
            elif np.mean(full_fits) < np.mean(other_fits):
                symbol = "+"
                wins[algo_name] += 1
            else:
                symbol = "-"
                losses[algo_name] += 1

            rows.append({
                "Image": img_name, "K": K,
                "vs": algo_name, "p_value": f"{p_val:.6f}",
                "result": symbol,
            })

            print(f"  {img_name} K={K:>2d} vs {algo_name:>15s}: "
                  f"p={p_val:.4f} {symbol}")

    pd.DataFrame(rows).to_csv(
        results_dir / "ablation_wilcoxon.csv", index=False
    )

    print("\n  Summary (E-MSSAO vs each variant):")
    for a in algo_names:
        if a == "E-MSSAO":
            continue
        total = wins[a] + ties[a] + losses[a]
        print(f"    vs {a:15s}: {wins[a]}W / {ties[a]}T / {losses[a]}L "
              f"(total {total})")


def _component_contribution(algo_names, fitness_by_config):
    """Show average rank of each variant to quantify component contribution."""
    print("\n  Average Rank Across All Configurations:")

    all_ranks = {a: [] for a in algo_names}

    for config_key in sorted(fitness_by_config.keys()):
        means = []
        for a in algo_names:
            fits = fitness_by_config[config_key][a]
            means.append(np.mean(fits))

        ranked = np.argsort(np.argsort(means)) + 1
        for i, a in enumerate(algo_names):
            all_ranks[a].append(ranked[i])

    print(f"    {'Algorithm':>15s}  {'Avg Rank':>8s}  {'Interpretation':>30s}")
    print(f"    {'-'*58}")

    rank_items = [(a, np.mean(r)) for a, r in all_ranks.items()]
    rank_items.sort(key=lambda x: x[1])

    interp = {
        "E-MSSAO": "Full algorithm",
        "MS-SAO": "Baseline (no enhancements)",
        "w/o HistInit": "Contribution of Hist Init",
        "w/o Valley": "Contribution of Valley Escape",
        "w/o Sort": "Contribution of Sort Repair",
        "w/o LocalRef": "Contribution of Local Refinement",
    }

    for a, avg_rank in rank_items:
        print(f"    {a:>15s}  {avg_rank:>8.2f}  {interp.get(a, ''):>30s}")


def _plot_ablation_heatmap(fitness_by_config, algo_names, figures_dir):
    """Heatmap showing rank of each variant per (image, K)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config_keys = sorted(fitness_by_config.keys())
    n_configs = len(config_keys)
    n_algos = len(algo_names)

    rank_matrix = np.zeros((n_algos, n_configs))

    for j, config_key in enumerate(config_keys):
        means = [np.mean(fitness_by_config[config_key][a]) for a in algo_names]
        ranks = np.argsort(np.argsort(means)) + 1
        rank_matrix[:, j] = ranks

    fig, ax = plt.subplots(figsize=(max(10, n_configs * 0.6), 4))
    im = ax.imshow(rank_matrix, cmap="RdYlGn_r", aspect="auto",
                   vmin=1, vmax=n_algos)

    ax.set_yticks(range(n_algos))
    ax.set_yticklabels(algo_names, fontsize=9)

    xlabels = [f"{img}\nK={K}" for img, K in config_keys]
    ax.set_xticks(range(n_configs))
    ax.set_xticklabels(xlabels, fontsize=7, rotation=45, ha="right")

    for i in range(n_algos):
        for j in range(n_configs):
            ax.text(j, i, f"{int(rank_matrix[i, j])}",
                    ha="center", va="center", fontsize=8,
                    color="white" if rank_matrix[i, j] >= 4 else "black")

    plt.colorbar(im, ax=ax, label="Rank (1=best)")
    ax.set_title("Ablation Study — Algorithm Rank per Configuration")
    plt.tight_layout()

    fig_path = figures_dir / "ablation_heatmap.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {fig_path}")


if __name__ == "__main__":
    main()
