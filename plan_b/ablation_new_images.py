"""
Ablation study — supplement for 3 new images (BrainMRI, Retina, Satellite).
Runs the same 6 configurations as the original ablation, then merges results.

Usage:
    python plan_b/ablation_new_images.py
    python plan_b/ablation_new_images.py --quick   # fast test
"""

import os, sys, time, argparse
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
NEW_IMAGES = ["BrainMRI", "Retina", "Satellite"]

ABLATION_ALGOS = {
    "MS-SAO": MSSAO,
    "w/o HistInit": EMSSAO_NoHistInit,
    "w/o Valley": EMSSAO_NoValley,
    "w/o Sort": EMSSAO_NoSort,
    "w/o LocalRef": EMSSAO_NoLocalRefine,
    "E-MSSAO": EnhancedMSSAO,
}

NEEDS_HISTOGRAM = {"w/o HistInit", "w/o Valley", "w/o Sort", "w/o LocalRef", "E-MSSAO"}


def _load_new_images():
    from PIL import Image
    images = {}
    for name in NEW_IMAGES:
        fpath = _IMG_DIR / f"{name}.png"
        if fpath.exists():
            img = np.array(Image.open(fpath).convert("L"))
            images[name] = img
            print(f"  Loaded {name}: {img.shape}")
        else:
            print(f"  WARNING: {fpath} not found!")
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

    K_values = [5, 10, 15, 20, 25]
    pop_size = 30
    max_iter = 300
    n_runs = 10
    n_workers = min(16, os.cpu_count() or 4)

    if args.quick:
        K_values = [5, 10, 15]
        pop_size = 20
        max_iter = 100
        n_runs = 3
        n_workers = min(8, os.cpu_count() or 4)

    results_dir = _BASE_DIR / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Ablation Study — NEW IMAGES SUPPLEMENT")
    print("=" * 70)
    print(f"  Images: {NEW_IMAGES}")
    print(f"  K={K_values}, pop={pop_size}, iter={max_iter}, runs={n_runs}, workers={n_workers}")

    images = _load_new_images()
    if len(images) < 3:
        print("ERROR: Not all 3 new images found!")
        return

    algo_names = list(ABLATION_ALGOS.keys())
    all_rows = []
    all_per_run = []
    fitness_by_config = {}

    total_tasks = len(images) * len(K_values) * len(algo_names)
    done = 0

    for img_name in sorted(images.keys()):
        image = images[img_name]
        histogram_1d = compute_histogram(image)
        hist_2d = compute_2d_histogram(image)
        print(f"\n{'=' * 70}")
        print(f"Image: {img_name} ({image.shape})")

        for K in K_values:
            print(f"\n  --- K={K} thresholds ---")
            config_key = (img_name, K)
            fitness_by_config[config_key] = {}
            seeds = [42 + i for i in range(n_runs)]

            for algo_name in algo_names:
                algo_class = ABLATION_ALGOS[algo_name]
                t0 = time.time()

                results = Parallel(n_jobs=n_workers)(
                    delayed(_run_single)(
                        algo_name, algo_class, hist_2d, K,
                        pop_size, max_iter, s, histogram_1d,
                    )
                    for s in seeds
                )
                elapsed = time.time() - t0

                fits = [r[1] for r in results]
                positions = [r[0] for r in results]
                fitness_by_config[config_key][algo_name] = fits

                psnr_list, ssim_list = [], []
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

                for run_id in range(n_runs):
                    all_per_run.append({
                        "Image": img_name, "K": K, "Algorithm": algo_name,
                        "Run": run_id + 1,
                        "Fitness": f"{fits[run_id]:.8f}",
                    })

                done += 1
                print(f"    [{done}/{total_tasks}] {algo_name:15s}: "
                      f"fit={mean_fit:.4f}±{std_fit:.4f}  "
                      f"PSNR={np.mean(psnr_list):.2f}  "
                      f"SSIM={np.mean(ssim_list):.4f}  ({elapsed:.0f}s)")

    # Save new-images-only results
    df_new = pd.DataFrame(all_rows)
    df_new.to_csv(results_dir / "ablation_new_images.csv", index=False)
    print(f"\nNew results saved: {results_dir / 'ablation_new_images.csv'}")

    df_per_run_new = pd.DataFrame(all_per_run)
    df_per_run_new.to_csv(results_dir / "ablation_new_per_run.csv", index=False)

    # Merge with original results
    orig_path = results_dir / "ablation_results.csv"
    if orig_path.exists():
        df_orig = pd.read_csv(orig_path)
        df_merged = pd.concat([df_orig, df_new], ignore_index=True)
        merged_path = results_dir / "ablation_results_13img.csv"
        df_merged.to_csv(merged_path, index=False)
        print(f"Merged results (13 images): {merged_path}")

        n_images = df_merged["Image"].nunique()
        n_scenarios = len(df_merged) // len(algo_names)
        print(f"  → {n_images} images, {n_scenarios} scenarios")
    else:
        print(f"WARNING: {orig_path} not found, cannot merge.")

    # Merge per-run
    orig_per_run_path = results_dir / "ablation_per_run.csv"
    if orig_per_run_path.exists():
        df_pr_orig = pd.read_csv(orig_per_run_path)
        df_pr_merged = pd.concat([df_pr_orig, df_per_run_new], ignore_index=True)
        df_pr_merged.to_csv(results_dir / "ablation_per_run_13img.csv", index=False)
        print(f"Merged per-run (13 images): {results_dir / 'ablation_per_run_13img.csv'}")

    # Compute updated table
    _compute_updated_table(results_dir)

    print("\n" + "=" * 70)
    print("ABLATION SUPPLEMENT COMPLETED!")
    print("=" * 70)


def _compute_updated_table(results_dir):
    """Compute the updated Table 4 data from merged 13-image results."""
    from scipy.stats import ranksums, friedmanchisquare

    merged_path = results_dir / "ablation_per_run_13img.csv"
    if not merged_path.exists():
        print("Cannot compute table: merged per-run file not found.")
        return

    df = pd.read_csv(merged_path)
    algo_names = ["E-MSSAO", "w/o HistInit", "w/o LocalRef", "w/o Valley", "w/o Sort", "MS-SAO"]

    scenarios = df.groupby(["Image", "K"]).ngroups
    print(f"\n{'=' * 70}")
    print(f"UPDATED TABLE 4 — Ablation Results ({df['Image'].nunique()} images, {scenarios} scenarios)")
    print(f"{'=' * 70}")

    # Average fitness per algorithm
    avg_fitness = {}
    for algo in algo_names:
        algo_df = df[df["Algorithm"] == algo]
        avg_fitness[algo] = algo_df["Fitness"].astype(float).mean()

    full_fit = avg_fitness["E-MSSAO"]

    # Friedman ranks
    scenario_groups = df.groupby(["Image", "K"])
    all_ranks = {a: [] for a in algo_names}

    for (img, k), group in scenario_groups:
        means = []
        for algo in algo_names:
            algo_runs = group[group["Algorithm"] == algo]["Fitness"].astype(float)
            means.append(algo_runs.mean())
        ranked = np.argsort(np.argsort(means)) + 1
        for i, algo in enumerate(algo_names):
            all_ranks[algo].append(ranked[i])

    avg_ranks = {a: np.mean(r) for a, r in all_ranks.items()}

    # Wilcoxon per scenario
    wtl = {}
    for algo in algo_names:
        if algo == "E-MSSAO":
            continue
        w, t, l = 0, 0, 0
        for (img, k), group in scenario_groups:
            full_runs = group[group["Algorithm"] == "E-MSSAO"]["Fitness"].astype(float).values
            other_runs = group[group["Algorithm"] == algo]["Fitness"].astype(float).values
            if len(full_runs) < 3 or len(other_runs) < 3:
                continue
            _, p = ranksums(full_runs, other_runs)
            if p >= 0.05:
                t += 1
            elif np.mean(full_runs) < np.mean(other_runs):
                w += 1
            else:
                l += 1
        wtl[algo] = (w, t, l)

    print(f"\n{'Algorithm':>20s} {'Avg Fitness':>12s} {'ΔFit':>8s} {'Rank':>6s} {'W/T/L':>12s}")
    print("-" * 65)
    for algo in algo_names:
        delta = abs(full_fit - avg_fitness[algo]) if algo != "E-MSSAO" else 0
        delta_str = "---" if algo == "E-MSSAO" else f"{delta:.2f}"
        wtl_str = "---" if algo == "E-MSSAO" else f"{wtl[algo][0]}/{wtl[algo][1]}/{wtl[algo][2]}"
        print(f"{algo:>20s} {avg_fitness[algo]:>12.2f} {delta_str:>8s} {avg_ranks[algo]:>6.2f} {wtl_str:>12s}")

    # Save as CSV for easy reference
    table_rows = []
    for algo in algo_names:
        delta = abs(full_fit - avg_fitness[algo]) if algo != "E-MSSAO" else None
        w, t, l = wtl.get(algo, (None, None, None))
        table_rows.append({
            "Variant": algo,
            "Avg_Fitness": f"{avg_fitness[algo]:.2f}",
            "Delta_Fit": f"{delta:.2f}" if delta is not None else "---",
            "Rank": f"{avg_ranks[algo]:.2f}",
            "W": w, "T": t, "L": l,
        })
    pd.DataFrame(table_rows).to_csv(results_dir / "ablation_table4_updated.csv", index=False)
    print(f"\nTable saved: {results_dir / 'ablation_table4_updated.csv'}")


if __name__ == "__main__":
    main()
