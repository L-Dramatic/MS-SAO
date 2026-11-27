"""
Compute aggregate statistics for paper tables from raw CSV data.
"""
import pandas as pd
import numpy as np
from scipy.stats import friedmanchisquare, rankdata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ============================================================
# Table 2: Mean Fitness averaged over 10 images, per K, per Algo
# ============================================================
df = pd.read_csv(PROJECT_ROOT / "experiments/results/segmentation_results.csv")

algos = ['PSO','GWO','WOA','SSA','HHO','EO','RIME','SAO','MS-SAO','E-MSSAO']
ks = [5, 10, 15, 20, 25]
images = df['Image'].unique()

print("="*80)
print("TABLE 2: Mean Fitness (averaged over 10 images) per Algorithm per K")
print("="*80)

# For each K, compute average Mean_Fitness across all 10 images
for k in ks:
    print(f"\n--- K={k} ---")
    for algo in algos:
        sub = df[(df['K']==k) & (df['Algorithm']==algo)]
        avg_fit = sub['Mean_Fitness'].mean()
        avg_std = sub['Std_Fitness'].mean()
        print(f"  {algo:>10s}: {avg_fit:.4f} ± {avg_std:.4f}")

# ============================================================
# Per-K Friedman Ranking
# ============================================================
print("\n" + "="*80)
print("PER-K FRIEDMAN RANKINGS")
print("="*80)

all_ranks = {algo: [] for algo in algos}

for k in ks:
    # For each image at this K, rank the algorithms
    k_ranks = {algo: [] for algo in algos}
    for img in images:
        fits = []
        for algo in algos:
            row = df[(df['Image']==img) & (df['K']==k) & (df['Algorithm']==algo)]
            fits.append(row['Mean_Fitness'].values[0])
        ranks = rankdata(fits)  # lower fitness = better = lower rank
        for j, algo in enumerate(algos):
            k_ranks[algo].append(ranks[j])
    
    print(f"\n--- K={k} ---")
    for algo in algos:
        avg_rank = np.mean(k_ranks[algo])
        all_ranks[algo].append(avg_rank)
        print(f"  {algo:>10s}: Rank = {avg_rank:.2f}")

print(f"\n--- Overall Average Rank ---")
for algo in algos:
    print(f"  {algo:>10s}: {np.mean(all_ranks[algo]):.2f}")

# ============================================================
# Per-opponent Wilcoxon W/T/L for E-MSSAO
# ============================================================
print("\n" + "="*80)
print("TABLE 3: Per-opponent W/T/L for E-MSSAO")
print("="*80)

wdf = pd.read_csv(PROJECT_ROOT / "experiments/results/segmentation_wilcoxon.csv")
emssao_rows = wdf[wdf['Our_Algo'] == 'E-MSSAO']

for opp in ['PSO','GWO','WOA','SSA','HHO','EO','RIME','SAO','MS-SAO']:
    sub = emssao_rows[emssao_rows['vs'] == opp]
    w = (sub['result'] == '+').sum()
    t = (sub['result'] == '=').sum()
    l = (sub['result'] == '-').sum()
    print(f"  E-MSSAO vs {opp:>7s}: {w}W / {t}T / {l}L")

# Same for MS-SAO
print("\nPer-opponent W/T/L for MS-SAO:")
mssao_rows = wdf[wdf['Our_Algo'] == 'MS-SAO']
for opp in ['PSO','GWO','WOA','SSA','HHO','EO','RIME','SAO','E-MSSAO']:
    sub = mssao_rows[mssao_rows['vs'] == opp]
    w = (sub['result'] == '+').sum()
    t = (sub['result'] == '=').sum()
    l = (sub['result'] == '-').sum()
    print(f"  MS-SAO vs {opp:>9s}: {w}W / {t}T / {l}L")

# ============================================================
# Time comparison
# ============================================================
print("\n" + "="*80)
print("TIME COMPARISON (avg seconds per image)")
print("="*80)

for k in ks:
    print(f"\n--- K={k} ---")
    for algo in algos:
        sub = df[(df['K']==k) & (df['Algorithm']==algo)]
        avg_time = sub['Time_s'].mean()
        print(f"  {algo:>10s}: {avg_time:.1f}s")

# ============================================================
# PSNR/SSIM comparison
# ============================================================
print("\n" + "="*80)
print("PSNR/SSIM (averaged over 10 images per K)")
print("="*80)

for k in ks:
    print(f"\n--- K={k} ---")
    for algo in algos:
        sub = df[(df['K']==k) & (df['Algorithm']==algo)]
        avg_psnr = sub['Mean_PSNR'].mean()
        avg_ssim = sub['Mean_SSIM'].mean()
        print(f"  {algo:>10s}: PSNR={avg_psnr:.2f}  SSIM={avg_ssim:.4f}")

# ============================================================
# Ablation: Avg Fitness per variant
# ============================================================
print("\n" + "="*80)
print("TABLE 4: Ablation - Average Fitness per variant")
print("="*80)

adf = pd.read_csv(PROJECT_ROOT / "experiments/results/ablation_results.csv")
abl_algos = ['MS-SAO', 'w/o HistInit', 'w/o Valley', 'w/o Sort', 'w/o LocalRef', 'E-MSSAO']

for variant in abl_algos:
    sub = adf[adf['Algorithm'] == variant]
    avg_fit = sub['Mean_Fitness'].mean()
    avg_psnr = sub['Mean_PSNR'].mean()
    avg_ssim = sub['Mean_SSIM'].mean()
    avg_time = sub['Time_s'].mean()
    print(f"  {variant:>15s}: fit={avg_fit:.4f}  PSNR={avg_psnr:.2f}  SSIM={avg_ssim:.4f}  Time={avg_time:.1f}s")

# Per-K ablation fitness
print("\nPer-K Ablation Avg Fitness:")
for k in ks:
    print(f"\n--- K={k} ---")
    for variant in abl_algos:
        sub = adf[(adf['K']==k) & (adf['Algorithm']==variant)]
        avg_fit = sub['Mean_Fitness'].mean()
        print(f"  {variant:>15s}: {avg_fit:.4f}")
