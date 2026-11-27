"""
Revision experiment: Run the main comparison on 3 new test images only.

Images: BrainMRI, Retina, Satellite
Config: Same as full experiment (pop=30, iter=500, 30 runs, 2D Kapur entropy)

Outputs saved to revision/results/ in the same CSV format as the original experiment,
so they can be merged with experiments/results/segmentation_per_run.csv for unified
statistical analysis.

Usage:
    python revision/run_new_images_experiment.py           # full (30 runs)
    python revision/run_new_images_experiment.py --quick   # quick test (3 runs)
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
    compute_histogram, compute_2d_histogram,
    segment_image, compute_psnr, compute_ssim,
)
from plan_b.enhanced_optimizer import EnhancedMSSAO
from plan_b.experiment import _run_single

_IMG_DIR = _BASE_DIR / "plan_b" / "test_images"

ALGO_MAP = {
    "PSO": PSO, "GWO": GWO, "WOA": WOA, "SSA": SSA,
    "HHO": HHO, "EO": EO, "RIME": RIME, "SAO": SAO,
    "MS-SAO": MSSAO, "E-MSSAO": EnhancedMSSAO,
}

NEW_IMAGES = ["BrainMRI", "Retina", "Satellite"]


def load_new_images():
    from PIL import Image
    images = {}
    for name in NEW_IMAGES:
        path = _IMG_DIR / f"{name}.png"
        if not path.exists():
            print(f"  WARNING: {path} not found, skipping {name}")
            continue
        img = np.array(Image.open(path).convert("L"))
        images[name] = img
        print(f"  Loaded {name}: {img.shape}, range=[{img.min()}-{img.max()}]")
    return images


def main():
    parser = argparse.ArgumentParser(description="Run experiment on new images")
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 3 runs, 100 iter")
    args = parser.parse_args()

    if args.quick:
        K_values = [5, 10, 15]
        pop_size, max_iter, n_runs = 20, 100, 3
        n_workers = min(8, os.cpu_count() or 4)
        mode_label = "QUICK TEST"
    else:
        K_values = [5, 10, 15, 20, 25]
        pop_size, max_iter, n_runs = 30, 500, 30
        n_workers = min(16, os.cpu_count() or 4)
        mode_label = "FULL"

    results_dir = _BASE_DIR / "revision" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'=' * 70}")
    print(f"REVISION EXPERIMENT — New Images Only ({mode_label})")
    print(f"{'=' * 70}")
    print(f"  Images: {NEW_IMAGES}")
    print(f"  K={K_values}, pop={pop_size}, iter={max_iter}, "
          f"runs={n_runs}, workers={n_workers}")
    print(f"  Entropy: 2D Kapur")
    print(f"  Output: {results_dir}")
    print()

    print("Loading images...")
    images = load_new_images()
    if not images:
        print("ERROR: No images loaded. Run download_new_images.py first.")
        sys.exit(1)
    print()

    algo_names = list(ALGO_MAP.keys())
    all_summary_rows = []
    all_per_run_rows = []
    all_convergence = {}

    total_configs = len(images) * len(K_values) * len(algo_names)
    done = 0
    t_start = time.time()

    for img_name in sorted(images.keys()):
        image = images[img_name]
        histogram_1d = compute_histogram(image)
        hist_2d = compute_2d_histogram(image)

        print(f"{'=' * 70}")
        print(f"Image: {img_name} ({image.shape})")

        for K in K_values:
            print(f"\n  --- K={K} thresholds ---")
            seeds = [42 + i for i in range(n_runs)]

            for algo_name in algo_names:
                algo_class = ALGO_MAP[algo_name]
                t0 = time.time()

                results = Parallel(n_jobs=n_workers)(
                    delayed(_run_single)(
                        algo_name, algo_class, hist_2d, K,
                        pop_size, max_iter, s,
                        "2d", histogram_1d,
                    )
                    for s in seeds
                )
                elapsed = time.time() - t0

                fits = [r[1] for r in results]
                positions = [r[0] for r in results]
                convergences = [r[2] for r in results]

                mean_conv = np.mean(convergences, axis=0).tolist()
                conv_key = f"{img_name}_K{K}_{algo_name}"
                all_convergence[conv_key] = mean_conv

                psnr_list = []
                ssim_list = []
                for pos in positions:
                    seg_img = segment_image(image, pos)
                    psnr_list.append(compute_psnr(image, seg_img))
                    ssim_list.append(compute_ssim(image, seg_img))

                mean_fit = np.mean(fits)
                std_fit = np.std(fits)
                best_fit = np.min(fits)

                summary_row = {
                    "Image": img_name,
                    "K": K,
                    "Algorithm": algo_name,
                    "Mean_Fitness": f"{mean_fit:.6f}",
                    "Std_Fitness": f"{std_fit:.6f}",
                    "Best_Fitness": f"{best_fit:.6f}",
                    "Mean_PSNR": f"{np.mean(psnr_list):.4f}",
                    "Std_PSNR": f"{np.std(psnr_list):.4f}",
                    "Mean_SSIM": f"{np.mean(ssim_list):.6f}",
                    "Std_SSIM": f"{np.std(ssim_list):.6f}",
                    "Time_s": f"{elapsed:.1f}",
                }
                all_summary_rows.append(summary_row)

                for run_id in range(n_runs):
                    all_per_run_rows.append({
                        "Image": img_name,
                        "K": K,
                        "Algorithm": algo_name,
                        "Run": run_id + 1,
                        "Fitness": f"{fits[run_id]:.8f}",
                        "PSNR": f"{psnr_list[run_id]:.4f}",
                        "SSIM": f"{ssim_list[run_id]:.6f}",
                    })

                done += 1
                eta = (time.time() - t_start) / done * (total_configs - done)
                print(f"    {algo_name:8s}: fit={mean_fit:.4f}±{std_fit:.4f}  "
                      f"PSNR={np.mean(psnr_list):.2f}  "
                      f"SSIM={np.mean(ssim_list):.4f}  "
                      f"({elapsed:.0f}s) [{done}/{total_configs}, ETA {eta/60:.0f}min]")

            # Save partial results after each (image, K) combo
            pd.DataFrame(all_summary_rows).to_csv(
                results_dir / "new_images_results_partial.csv", index=False)

    # === Save Final Results ===
    df_summary = pd.DataFrame(all_summary_rows)
    df_summary.to_csv(results_dir / "new_images_results.csv", index=False)
    print(f"\nSummary saved to: {results_dir / 'new_images_results.csv'}")

    df_per_run = pd.DataFrame(all_per_run_rows)
    df_per_run.to_csv(results_dir / "new_images_per_run.csv", index=False)
    print(f"Per-run data saved to: {results_dir / 'new_images_per_run.csv'}")

    with open(results_dir / "new_images_convergence.json", "w") as f:
        json.dump(all_convergence, f)
    print(f"Convergence saved to: {results_dir / 'new_images_convergence.json'}")

    # === Print Summary Table ===
    total_time = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"EXPERIMENT COMPLETE — Total time: {total_time/60:.1f} minutes")
    print(f"{'=' * 70}")

    for img_name in sorted(images.keys()):
        print(f"\n  {img_name}:")
        for K in K_values:
            subset = df_summary[(df_summary["Image"] == img_name) &
                                (df_summary["K"] == K)]
            best_row = subset.loc[subset["Mean_Fitness"].astype(float).idxmin()]
            print(f"    K={K:2d}: best={best_row['Algorithm']:8s} "
                  f"fit={float(best_row['Mean_Fitness']):.4f}")

    print(f"\nNext step: run revision/merge_and_analyze.py to combine with "
          f"original 10-image data and recompute unified statistics.")


if __name__ == "__main__":
    main()
