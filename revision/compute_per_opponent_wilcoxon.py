"""
Compute per-opponent Wilcoxon W/T/L breakdown for the merged 65-scenario data.
This is needed to update Table 3 (per-opponent statistical comparison) in the paper.
"""
import pandas as pd
import numpy as np
from scipy.stats import ranksums
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "results"

ALGO_ORDER = ["RIME", "PSO", "EO", "SSA", "SAO", "MS-SAO", "HHO", "WOA", "GWO"]


def main():
    df = pd.read_csv(OUT_DIR / "merged_per_run.csv")
    df["Fitness"] = pd.to_numeric(df["Fitness"], errors="coerce")

    friedman = pd.read_json(OUT_DIR / "merged_friedman.json")

    print("=" * 70)
    print("PER-OPPONENT WILCOXON BREAKDOWN (E-MSSAO, 65 scenarios)")
    print("=" * 70)

    scenarios = df.groupby(["Image", "K"]).groups.keys()

    results = {}
    for opp in ALGO_ORDER:
        w, t, l = 0, 0, 0
        for (img, K) in scenarios:
            our = df[(df["Image"] == img) & (df["K"] == K) & (df["Algorithm"] == "E-MSSAO")]["Fitness"].values
            other = df[(df["Image"] == img) & (df["K"] == K) & (df["Algorithm"] == opp)]["Fitness"].values
            if len(our) < 5 or len(other) < 5:
                continue
            _, p = ranksums(our, other)
            if p >= 0.05:
                t += 1
            elif np.mean(our) < np.mean(other):
                w += 1
            else:
                l += 1
        results[opp] = {"W": w, "T": t, "L": l}

    # Print in paper table format
    print(f"\n{'Opponent':<10s}  {'Rank':>5s}  {'Delta':>6s}  {'Sig':>4s}  {'W':>3s}  {'T':>3s}  {'L':>3s}")
    print("-" * 45)

    ranks = {}
    with open(OUT_DIR / "merged_friedman.json") as f:
        import json
        fd = json.load(f)
        ranks = fd["avg_ranks"]
    cd = fd["CD"]
    e_rank = ranks.get("E-MSSAO", 0)

    total_w, total_t, total_l = 0, 0, 0
    table_rows = []
    for opp in ALGO_ORDER:
        r = results[opp]
        opp_rank = ranks.get(opp, 0)
        delta = abs(e_rank - opp_rank)
        sig = "Yes" if delta > cd else "No"
        print(f"{opp:<10s}  {opp_rank:>5.2f}  {delta:>6.2f}  {sig:>4s}  {r['W']:>3d}  {r['T']:>3d}  {r['L']:>3d}")
        total_w += r["W"]
        total_t += r["T"]
        total_l += r["L"]
        table_rows.append({
            "Opponent": opp, "Rank": round(opp_rank, 2),
            "Delta": round(delta, 2), "Significant": sig,
            "W": r["W"], "T": r["T"], "L": r["L"],
        })

    print(f"{'TOTAL':<10s}  {'':>5s}  {'':>6s}  {'':>4s}  {total_w:>3d}  {total_t:>3d}  {total_l:>3d}")
    print(f"\nWin rate: {total_w/(total_w+total_t+total_l)*100:.1f}%")

    table_rows.append({
        "Opponent": "TOTAL", "Rank": "", "Delta": "", "Significant": "",
        "W": total_w, "T": total_t, "L": total_l,
    })
    pd.DataFrame(table_rows).to_csv(OUT_DIR / "per_opponent_wilcoxon.csv", index=False)
    print(f"\nSaved to: {OUT_DIR / 'per_opponent_wilcoxon.csv'}")


if __name__ == "__main__":
    main()
