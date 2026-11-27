"""Verify data integrity: original, new, and merged datasets."""
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

print("=" * 60)
print("DATA INTEGRITY VERIFICATION")
print("=" * 60)

# ===== Original data =====
print("\n[1] Original experiment data")
orig_pr = pd.read_csv(PROJECT_ROOT / "experiments/results/segmentation_per_run.csv")
print(f"  File: segmentation_per_run.csv")
print(f"  Rows: {len(orig_pr)}")
orig_imgs = sorted(orig_pr["Image"].unique())
print(f"  Images ({len(orig_imgs)}): {orig_imgs}")
print(f"  K values: {sorted(orig_pr['K'].unique())}")
print(f"  Algorithms ({len(orig_pr['Algorithm'].unique())}): {sorted(orig_pr['Algorithm'].unique())}")
runs_per_group = orig_pr.groupby(["Image", "K", "Algorithm"]).size().unique()
print(f"  Runs per (Image, K, Algo): {runs_per_group}")
expected = 10 * 5 * 10 * 30
print(f"  Expected rows: 10 imgs x 5 K x 10 algos x 30 runs = {expected}")
print(f"  MATCH: {'YES' if len(orig_pr) == expected else 'NO !!!'}")

# ===== New data =====
print("\n[2] New images experiment data")
new_pr = pd.read_csv(PROJECT_ROOT / "revision/results/new_images_per_run.csv")
print(f"  File: new_images_per_run.csv")
print(f"  Rows: {len(new_pr)}")
new_imgs = sorted(new_pr["Image"].unique())
print(f"  Images ({len(new_imgs)}): {new_imgs}")
print(f"  K values: {sorted(new_pr['K'].unique())}")
print(f"  Algorithms ({len(new_pr['Algorithm'].unique())}): {sorted(new_pr['Algorithm'].unique())}")
runs_per_group2 = new_pr.groupby(["Image", "K", "Algorithm"]).size().unique()
print(f"  Runs per (Image, K, Algo): {runs_per_group2}")
expected2 = 3 * 5 * 10 * 30
print(f"  Expected rows: 3 imgs x 5 K x 10 algos x 30 runs = {expected2}")
print(f"  MATCH: {'YES' if len(new_pr) == expected2 else 'NO !!!'}")

# ===== Overlap check =====
print("\n[3] Overlap check")
overlap = set(orig_imgs) & set(new_imgs)
print(f"  Original images: {set(orig_imgs)}")
print(f"  New images:      {set(new_imgs)}")
if overlap:
    print(f"  !!! OVERLAP FOUND: {overlap}")
else:
    print(f"  No overlap - GOOD")

# ===== Merged data =====
print("\n[4] Merged data verification")
merged_pr = pd.read_csv(PROJECT_ROOT / "revision/results/merged_per_run.csv")
print(f"  File: merged_per_run.csv")
print(f"  Rows: {len(merged_pr)}")
all_imgs = sorted(merged_pr["Image"].unique())
print(f"  Images ({len(all_imgs)}): {all_imgs}")
print(f"  Total scenarios: {merged_pr.groupby(['Image', 'K']).ngroups}")
print(f"  Expected rows: {expected} + {expected2} = {expected + expected2}")
print(f"  MATCH: {'YES' if len(merged_pr) == expected + expected2 else 'NO !!!'}")
runs_merged = merged_pr.groupby(["Image", "K", "Algorithm"]).size().unique()
print(f"  Runs per (Image, K, Algo): {runs_merged}")

# ===== Merged summary =====
merged_sum = pd.read_csv(PROJECT_ROOT / "revision/results/merged_results.csv")
print(f"\n  merged_results.csv: {len(merged_sum)} rows")
print(f"  Expected: 13 x 5 x 10 = {13 * 5 * 10}")
print(f"  MATCH: {'YES' if len(merged_sum) == 650 else 'NO !!!'}")

# ===== Cross-validation: original data not corrupted =====
print("\n[5] Cross-validation: original data preserved in merge")
orig_sum = pd.read_csv(PROJECT_ROOT / "experiments/results/segmentation_results.csv")
checks = [
    ("Airplane", 10, "E-MSSAO"), ("Airplane", 25, "RIME"),
    ("Baboon", 15, "E-MSSAO"), ("Baboon", 20, "RIME"),
    ("Moon", 5, "PSO"), ("Moon", 25, "E-MSSAO"),
    ("Brick", 10, "RIME"), ("Cameraman", 20, "GWO"),
]
all_ok = True
for img, K, algo in checks:
    orig_row = orig_sum[(orig_sum["Image"] == img) & (orig_sum["K"] == K) & (orig_sum["Algorithm"] == algo)]
    merged_row = merged_sum[(merged_sum["Image"] == img) & (merged_sum["K"] == K) & (merged_sum["Algorithm"] == algo)]
    if len(orig_row) > 0 and len(merged_row) > 0:
        o_fit = float(orig_row["Mean_Fitness"].values[0])
        m_fit = float(merged_row["Mean_Fitness"].values[0])
        ok = abs(o_fit - m_fit) < 0.01
        status = "OK" if ok else "MISMATCH !!!"
        print(f"  {img:12s} K={K:>2d} {algo:>10s}: orig={o_fit:.6f}  merged={m_fit:.6f}  {status}")
        if not ok:
            all_ok = False

# ===== Cross-validation: new data preserved in merge =====
print("\n[6] Cross-validation: new data preserved in merge")
new_sum = pd.read_csv(PROJECT_ROOT / "revision/results/new_images_results.csv")
checks2 = [
    ("BrainMRI", 5, "E-MSSAO"), ("BrainMRI", 25, "RIME"),
    ("Retina", 10, "RIME"), ("Retina", 25, "E-MSSAO"),
    ("Satellite", 15, "PSO"), ("Satellite", 25, "E-MSSAO"),
]
for img, K, algo in checks2:
    new_row = new_sum[(new_sum["Image"] == img) & (new_sum["K"] == K) & (new_sum["Algorithm"] == algo)]
    merged_row = merged_sum[(merged_sum["Image"] == img) & (merged_sum["K"] == K) & (merged_sum["Algorithm"] == algo)]
    if len(new_row) > 0 and len(merged_row) > 0:
        n_fit = float(new_row["Mean_Fitness"].values[0])
        m_fit = float(merged_row["Mean_Fitness"].values[0])
        ok = abs(n_fit - m_fit) < 0.01
        status = "OK" if ok else "MISMATCH !!!"
        print(f"  {img:12s} K={K:>2d} {algo:>10s}: new={n_fit:.6f}  merged={m_fit:.6f}  {status}")
        if not ok:
            all_ok = False

# ===== Final verdict =====
print("\n" + "=" * 60)
if all_ok:
    print("ALL CHECKS PASSED - Data integrity verified!")
else:
    print("!!! SOME CHECKS FAILED - Review data carefully!")
print("=" * 60)
