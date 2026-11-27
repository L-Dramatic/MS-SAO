"""Compute all data needed for paper tables from merged results."""
import pandas as pd
import numpy as np
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(PROJECT_ROOT / "revision/results/merged_results.csv")

with open(PROJECT_ROOT / "revision/results/merged_friedman.json") as f:
    friedman = json.load(f)

with open(PROJECT_ROOT / "revision/results/friedman_by_K.json") as f:
    ranks_by_K = json.load(f)

algos_order = ["PSO","GWO","WOA","SSA","HHO","EO","RIME","SAO","MS-SAO","E-MSSAO"]

print("=" * 80)
print("TABLE 2: Average fitness (mean±std) across 13 test images, by K")
print("=" * 80)

for algo in algos_order:
    adf = df[df["Algorithm"] == algo]
    parts = []
    for K in [5,10,15,20,25]:
        kdf = adf[adf["K"] == K]
        m = kdf["Mean_Fitness"].mean()
        s = kdf["Std_Fitness"].mean()
        parts.append(f"{m:.2f}±{s:.2f}")
    rank = friedman["avg_ranks"][algo]
    print(f"  {algo:>8s}: {' & '.join(parts)} & {rank:.2f}")

# Best and second-best per K
print("\nBest/second per K:")
for K in [5,10,15,20,25]:
    kdf = df[df["K"] == K].groupby("Algorithm")["Mean_Fitness"].mean()
    sorted_algos = kdf.sort_values()
    print(f"  K={K}: 1st={sorted_algos.index[0]} ({sorted_algos.values[0]:.2f}), "
          f"2nd={sorted_algos.index[1]} ({sorted_algos.values[1]:.2f})")

# PSNR/SSIM at K=25
print("\n" + "=" * 80)
print("PSNR/SSIM at K=25 (for text)")
print("=" * 80)
for algo in ["E-MSSAO", "RIME", "PSO"]:
    adf = df[(df["Algorithm"] == algo) & (df["K"] == 25)]
    psnr = adf["Mean_PSNR"].mean()
    ssim = adf["Mean_SSIM"].mean()
    print(f"  {algo}: PSNR={psnr:.2f}, SSIM={ssim:.4f}")

# Per-K rank for E-MSSAO and RIME
print("\n" + "=" * 80)
print("Per-K Friedman Ranks: E-MSSAO vs RIME")
print("=" * 80)
for K in ["5","10","15","20","25"]:
    er = ranks_by_K[K]["E-MSSAO"]
    rr = ranks_by_K[K]["RIME"]
    leader = "E-MSSAO" if er < rr else "RIME"
    print(f"  K={K}: E-MSSAO={er:.2f}, RIME={rr:.2f} → {leader}")

# Wilcoxon aggregate
wdf = pd.read_csv(PROJECT_ROOT / "revision/results/per_opponent_wilcoxon.csv")
total_w = wdf[wdf["Opponent"] != "TOTAL"]["W"].sum()
total_t = wdf[wdf["Opponent"] != "TOTAL"]["T"].sum()
total_l = wdf[wdf["Opponent"] != "TOTAL"]["L"].sum()
total_all = total_w + total_t + total_l
print(f"\nWilcoxon total: {total_w}W / {total_t}T / {total_l}L out of {total_all}")
print(f"Win rate: {total_w/total_all*100:.1f}%")

# Losses detail
print("\nLoss scenarios (need to check per_run data):")
# From merged data, check which scenarios E-MSSAO lost
per_run = pd.read_csv(PROJECT_ROOT / "revision/results/merged_per_run.csv")
from scipy.stats import ranksums
for _, row in wdf[wdf["Opponent"] != "TOTAL"].iterrows():
    opp = row["Opponent"]
    if row["L"] > 0:
        print(f"  vs {opp}: {int(row['L'])} losses")
        # Find specific loss scenarios
        for img in df["Image"].unique():
            for K in [5,10,15,20,25]:
                e_runs = per_run[(per_run["Image"]==img) & (per_run["K"]==K) & 
                                 (per_run["Algorithm"]=="E-MSSAO")]["Fitness"].values
                o_runs = per_run[(per_run["Image"]==img) & (per_run["K"]==K) & 
                                 (per_run["Algorithm"]==opp)]["Fitness"].values
                if len(e_runs) > 0 and len(o_runs) > 0:
                    stat, p = ranksums(e_runs, o_runs, alternative="less")
                    if p < 0.05:
                        print(f"    LOSS: {img} K={K} (p={p:.4f})")

# Fitness range at K=5
print("\n" + "=" * 80)
print("Fitness range at K=5:")
k5 = df[df["K"]==5].groupby("Algorithm")["Mean_Fitness"].mean()
print(f"  Range: {k5.max() - k5.min():.2f}")

# E-MSSAO time at K=25 from merged results
print("\nE-MSSAO average time per image:")
for K in [5,10,15,20,25]:
    # time is not in merged_results, check if available
    pass

print("\nDone.")
