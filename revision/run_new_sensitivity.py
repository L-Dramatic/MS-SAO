"""
Run sensitivity experiment on 3 new images (BrainMRI, Retina, Satellite).
Matches configuration of plan_b/sensitivity_experiment.py exactly.

Config: 3 params x 5 values x 3 images x 5 K x 10 runs = 2,250 runs
Expected time: ~15-20 minutes
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from plan_b.fitness import (
    compute_histogram, compute_2d_histogram,
    make_kapur_fitness_2d,
)
from plan_b.enhanced_optimizer import EnhancedMSSAO

IMG_DIR = BASE_DIR / "plan_b" / "test_images"
OUT_DIR = BASE_DIR / "revision" / "results"

NEW_IMAGES = ["BrainMRI", "Retina", "Satellite"]

K_VALUES = [5, 10, 15, 20, 25]
POP_SIZE = 30
MAX_ITER = 300
N_RUNS = 10
N_WORKERS = min(16, os.cpu_count() or 4)
SEEDS = [42 + i for i in range(N_RUNS)]

PARAM_CONFIGS = {
    "sigma": [1.0, 3.0, 5.0, 7.0, 10.0],
    "perturbation_init": [0.5, 1.0, 3.0, 5.0, 10.0],
    "perturbation_escape": [0.5, 1.0, 2.0, 4.0, 8.0],
}
DEFAULTS = {"sigma": 5.0, "perturbation_init": 3.0, "perturbation_escape": 2.0}


def load_new_images():
    from PIL import Image
    images = {}
    for name in NEW_IMAGES:
        p = IMG_DIR / f"{name}.png"
        if p.exists():
            img = np.array(Image.open(p).convert("L"))
            images[name] = img
            print(f"  Loaded {name}: {img.shape}")
        else:
            print(f"  WARNING: {p} not found!")
    return images


def run_single(hist_2d, hist_1d, K, seed, extra_kwargs):
    fitness_func = make_kapur_fitness_2d(hist_2d)
    lb = np.zeros(K)
    ub = np.full(K, 255.0)
    kwargs = dict(
        fitness_func=fitness_func, dim=K, lb=lb, ub=ub,
        pop_size=POP_SIZE, max_iter=MAX_ITER, seed=seed,
        histogram_1d=hist_1d,
    )
    kwargs.update(extra_kwargs)
    opt = EnhancedMSSAO(**kwargs)
    _, best_fit, _ = opt.optimize()
    return best_fit


def main():
    print("=" * 60)
    print("SENSITIVITY EXPERIMENT ON NEW IMAGES")
    print(f"Config: {len(PARAM_CONFIGS)} params x 5 values x "
          f"{len(NEW_IMAGES)} imgs x {len(K_VALUES)} K x {N_RUNS} runs")
    print(f"Workers: {N_WORKERS}")
    print("=" * 60)

    images = load_new_images()
    if not images:
        print("No images loaded!")
        return

    rows = []
    total_configs = sum(len(v) for v in PARAM_CONFIGS.values()) * len(images) * len(K_VALUES)
    done = 0
    t_start = time.time()

    for param_name, values in PARAM_CONFIGS.items():
        for val in values:
            extra_kwargs = {}
            for pn, dv in DEFAULTS.items():
                extra_kwargs[pn] = val if pn == param_name else dv

            for img_name in sorted(images.keys()):
                img = images[img_name]
                hist_1d = compute_histogram(img)
                hist_2d = compute_2d_histogram(img)

                for K in K_VALUES:
                    t0 = time.time()
                    fits = Parallel(n_jobs=N_WORKERS)(
                        delayed(run_single)(hist_2d, hist_1d, K, s, extra_kwargs)
                        for s in SEEDS
                    )
                    elapsed = time.time() - t0
                    done += 1

                    from plan_b.fitness import segment_image, compute_psnr, compute_ssim
                    mean_fit = np.mean(fits)
                    std_fit = np.std(fits)

                    rows.append({
                        "Parameter": param_name,
                        "Value": val,
                        "Image": img_name,
                        "K": K,
                        "Mean_Fitness": mean_fit,
                        "Std_Fitness": std_fit,
                        "Time_s": elapsed,
                    })

                    pct = done / total_configs * 100
                    print(f"  [{done}/{total_configs} {pct:.0f}%] "
                          f"{param_name}={val} {img_name} K={K}: "
                          f"fit={mean_fit:.4f}+/-{std_fit:.4f} ({elapsed:.1f}s)")

    df = pd.DataFrame(rows)
    out_path = OUT_DIR / "new_images_sensitivity.csv"
    df.to_csv(out_path, index=False)

    total_time = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"DONE! Total time: {total_time/60:.1f} minutes")
    print(f"Results saved to: {out_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
