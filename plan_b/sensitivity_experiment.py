"""
Parameter sensitivity analysis for E-MSSAO.

One-factor-at-a-time (OFAT) study: vary each hyperparameter while keeping
others at their default values and observe the effect on fitness / PSNR / SSIM.

Parameters studied:
  - sigma:              Gaussian smoothing sigma for histogram peak/valley detection
  - perturbation_init:  Std-dev of noise added during histogram-guided initialization
  - perturbation_escape: Std-dev of noise added during valley-jump escape

Outputs (in experiments/results/):
  - sensitivity_results.csv
  - sensitivity_sigma.png
  - sensitivity_perturbation_init.png
  - sensitivity_perturbation_escape.png

Usage:
    python plan_b/sensitivity_experiment.py            # medium config
    python plan_b/sensitivity_experiment.py --quick     # quick test (~3 min)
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

from plan_b.fitness import (
    compute_histogram, compute_2d_histogram,
    make_kapur_fitness_2d, segment_image,
    compute_psnr, compute_ssim,
)
from plan_b.enhanced_optimizer import EnhancedMSSAO

_IMG_DIR = Path(__file__).resolve().parent / "test_images"

PARAM_GRID = {
    "sigma":              [1, 3, 5, 7, 10],
    "perturbation_init":  [0.5, 1.0, 3.0, 5.0, 10.0],
    "perturbation_escape": [0.5, 1.0, 2.0, 4.0, 8.0],
}

DEFAULTS = {
    "sigma": 5,
    "perturbation_init": 3.0,
    "perturbation_escape": 2.0,
}


def get_config(mode="medium"):
    if mode == "quick":
        return dict(
            K_values=[5, 10],
            pop_size=20, max_iter=150, n_runs=5,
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


def _run_single(hist_2d, histogram_1d, K, pop_size, max_iter, seed,
                sigma, perturbation_init, perturbation_escape):
    fitness_func = make_kapur_fitness_2d(hist_2d)
    lb = np.zeros(K)
    ub = np.full(K, 255.0)

    optimizer = EnhancedMSSAO(
        fitness_func=fitness_func, dim=K, lb=lb, ub=ub,
        pop_size=pop_size, max_iter=max_iter, seed=seed,
        histogram_1d=histogram_1d,
        sigma=sigma,
        perturbation_init=perturbation_init,
        perturbation_escape=perturbation_escape,
    )
    best_pos, best_fit, _ = optimizer.optimize()
    return best_pos, best_fit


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

    print(f"Parameter Sensitivity Analysis — {mode.upper()}")
    print("=" * 70)
    print(f"  K={config['K_values']}, pop={config['pop_size']}, "
          f"iter={config['max_iter']}, runs={config['n_runs']}, "
          f"workers={config['n_workers']}")

    images = _load_test_images()
    img_names = sorted(images.keys())
    print(f"  Loaded {len(images)} test images: {img_names}")
    print(f"  Default params: {DEFAULTS}")
    print()

    precomputed = {}
    for img_name in img_names:
        image = images[img_name]
        precomputed[img_name] = {
            "image": image,
            "hist_1d": compute_histogram(image),
            "hist_2d": compute_2d_histogram(image),
        }

    all_rows = []
    seeds = [42 + i for i in range(config["n_runs"])]

    for param_name, param_values in PARAM_GRID.items():
        print(f"\n{'=' * 70}")
        print(f"Parameter: {param_name}")
        print(f"  Values: {param_values}  (default={DEFAULTS[param_name]})")
        print(f"{'=' * 70}")

        for val in param_values:
            current_params = dict(DEFAULTS)
            current_params[param_name] = val
            is_default = (val == DEFAULTS[param_name])
            tag = " (DEFAULT)" if is_default else ""
            print(f"\n  {param_name}={val}{tag}")

            val_fits = []
            val_psnrs = []
            val_ssims = []

            for img_name in img_names:
                pc = precomputed[img_name]
                image = pc["image"]

                for K in config["K_values"]:
                    t0 = time.time()

                    results = Parallel(n_jobs=config["n_workers"])(
                        delayed(_run_single)(
                            pc["hist_2d"], pc["hist_1d"], K,
                            config["pop_size"], config["max_iter"], s,
                            current_params["sigma"],
                            current_params["perturbation_init"],
                            current_params["perturbation_escape"],
                        )
                        for s in seeds
                    )
                    elapsed = time.time() - t0

                    fits = [r[1] for r in results]
                    psnrs = [compute_psnr(image, segment_image(image, r[0]))
                             for r in results]
                    ssims = [compute_ssim(image, segment_image(image, r[0]))
                             for r in results]

                    val_fits.extend(fits)
                    val_psnrs.extend(psnrs)
                    val_ssims.extend(ssims)

                    all_rows.append({
                        "Parameter": param_name,
                        "Value": val,
                        "Image": img_name,
                        "K": K,
                        "Mean_Fitness": np.mean(fits),
                        "Std_Fitness": np.std(fits),
                        "Mean_PSNR": np.mean(psnrs),
                        "Mean_SSIM": np.mean(ssims),
                        "Time_s": elapsed,
                    })

                    print(f"    {img_name} K={K:>2d}: "
                          f"fit={np.mean(fits):.4f}±{np.std(fits):.4f}  "
                          f"PSNR={np.mean(psnrs):.2f}  "
                          f"SSIM={np.mean(ssims):.4f}  ({elapsed:.0f}s)")

            print(f"  >> Overall: fit={np.mean(val_fits):.4f}  "
                  f"PSNR={np.mean(val_psnrs):.2f}  "
                  f"SSIM={np.mean(val_ssims):.4f}")

    df = pd.DataFrame(all_rows)
    csv_path = results_dir / "sensitivity_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    _plot_sensitivity(df, figures_dir)

    print("\n" + "=" * 70)
    print("PARAMETER SENSITIVITY ANALYSIS COMPLETED!")
    print("=" * 70)


def _plot_sensitivity(df, figures_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for param_name in PARAM_GRID:
        sub = df[df["Parameter"] == param_name]
        if sub.empty:
            continue

        grouped = sub.groupby("Value").agg(
            Fitness_mean=("Mean_Fitness", "mean"),
            Fitness_std=("Mean_Fitness", "std"),
            PSNR_mean=("Mean_PSNR", "mean"),
            PSNR_std=("Mean_PSNR", "std"),
            SSIM_mean=("Mean_SSIM", "mean"),
            SSIM_std=("Mean_SSIM", "std"),
        ).reset_index()

        grouped = grouped.sort_values("Value")
        vals = grouped["Value"].values

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

        default_val = DEFAULTS[param_name]

        for ax, metric, ylabel, color in [
            (axes[0], "Fitness", "Fitness (↓ better)", "#e15759"),
            (axes[1], "PSNR", "PSNR (dB) (↑ better)", "#4e79a7"),
            (axes[2], "SSIM", "SSIM (↑ better)", "#59a14f"),
        ]:
            means = grouped[f"{metric}_mean"].values
            stds = grouped[f"{metric}_std"].values

            ax.errorbar(vals, means, yerr=stds, marker='o', capsize=4,
                        color=color, linewidth=2, markersize=8)

            default_idx = np.where(np.isclose(vals, default_val))[0]
            if len(default_idx) > 0:
                di = default_idx[0]
                ax.axvline(x=default_val, color='gray', linestyle='--',
                           alpha=0.5, label=f"default={default_val}")
                ax.plot(vals[di], means[di], 'D', color='gold',
                        markersize=12, zorder=5, markeredgecolor='black',
                        markeredgewidth=1.5)

            ax.set_xlabel(param_name, fontsize=11)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9)

            if all(v > 0 for v in vals):
                range_val = max(means) - min(means)
                if range_val > 0:
                    sensitivity = range_val / np.mean(means) * 100
                    ax.set_title(f"{metric} (range: {sensitivity:.1f}%)",
                                 fontsize=10)
                else:
                    ax.set_title(metric, fontsize=10)

        fig.suptitle(f"Parameter Sensitivity: {param_name}", fontsize=13,
                     fontweight="bold")
        plt.tight_layout()
        fig_path = figures_dir / f"sensitivity_{param_name}.png"
        plt.savefig(fig_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Figure saved: {fig_path}")

    _plot_sensitivity_heatmap(df, figures_dir)


def _plot_sensitivity_heatmap(df, figures_dir):
    """Heatmap: parameter value × K → mean fitness (averaged over images)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for param_name in PARAM_GRID:
        sub = df[df["Parameter"] == param_name]
        if sub.empty:
            continue

        pivot = sub.groupby(["Value", "K"])["Mean_Fitness"].mean().reset_index()
        pivot_table = pivot.pivot(index="Value", columns="K",
                                  values="Mean_Fitness")

        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(pivot_table.values, cmap="RdYlGn_r", aspect="auto")

        ax.set_yticks(range(len(pivot_table.index)))
        ax.set_yticklabels([f"{v}" for v in pivot_table.index])
        ax.set_xticks(range(len(pivot_table.columns)))
        ax.set_xticklabels([f"K={k}" for k in pivot_table.columns])

        for i in range(len(pivot_table.index)):
            for j in range(len(pivot_table.columns)):
                val = pivot_table.values[i, j]
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=9, color="white" if val > np.median(
                            pivot_table.values) else "black")

        default_val = DEFAULTS[param_name]
        default_idx = list(pivot_table.index).index(default_val) \
            if default_val in pivot_table.index.tolist() else None
        if default_idx is not None:
            ax.axhline(y=default_idx, color="gold", linewidth=2,
                       linestyle="--", alpha=0.8)

        plt.colorbar(im, ax=ax, label="Mean Fitness (lower=better)")
        ax.set_ylabel(param_name)
        ax.set_title(f"Sensitivity Heatmap: {param_name} × K")
        plt.tight_layout()

        fig_path = figures_dir / f"sensitivity_{param_name}_heatmap.png"
        plt.savefig(fig_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Figure saved: {fig_path}")


if __name__ == "__main__":
    main()
