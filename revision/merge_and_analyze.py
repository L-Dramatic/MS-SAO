"""
Merge original (10 images) and new (3 images) experiment results,
then recompute all statistical tests on the combined 13-image, 65-scenario dataset.

Outputs (to revision/results/):
  - merged_results.csv             Combined summary (13 images)
  - merged_per_run.csv             Combined per-run data
  - merged_friedman.json           Friedman test on 65 scenarios
  - merged_nemenyi.csv             Nemenyi pairwise comparisons
  - merged_wilcoxon.csv            Wilcoxon rank-sum tests
  - merged_cd_diagram.png          Updated CD diagram
  - merged_cd_diagram.pdf          PDF version for LaTeX
  - friedman_by_K.json             Friedman ranks broken down by K
  - win_tie_loss_by_K.json         W/T/L breakdown by K for paper text
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import friedmanchisquare, rankdata, ranksums

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

ORIG_DIR = BASE_DIR / "experiments" / "results"
NEW_DIR = BASE_DIR / "revision" / "results"
OUT_DIR = NEW_DIR

ALGO_ORDER = ["PSO", "GWO", "WOA", "SSA", "HHO", "EO", "RIME", "SAO", "MS-SAO", "E-MSSAO"]


def load_and_merge():
    """Merge original and new per-run CSVs."""
    df_orig = pd.read_csv(ORIG_DIR / "segmentation_per_run.csv")
    df_new = pd.read_csv(NEW_DIR / "new_images_per_run.csv")

    for col in ["Fitness", "PSNR", "SSIM"]:
        df_orig[col] = pd.to_numeric(df_orig[col], errors="coerce")
        df_new[col] = pd.to_numeric(df_new[col], errors="coerce")

    df_merged = pd.concat([df_orig, df_new], ignore_index=True)
    print(f"Merged per-run data: {len(df_orig)} + {len(df_new)} = {len(df_merged)} rows")

    images = sorted(df_merged["Image"].unique())
    print(f"Images ({len(images)}): {images}")

    K_values = sorted(df_merged["K"].unique())
    print(f"K values: {K_values}")
    print(f"Total scenarios: {len(images) * len(K_values)}")

    return df_merged


def compute_summary(df):
    """Compute summary statistics from per-run data."""
    rows = []
    for (img, K, algo), grp in df.groupby(["Image", "K", "Algorithm"]):
        rows.append({
            "Image": img, "K": K, "Algorithm": algo,
            "Mean_Fitness": grp["Fitness"].mean(),
            "Std_Fitness": grp["Fitness"].std(),
            "Best_Fitness": grp["Fitness"].min(),
            "Mean_PSNR": grp["PSNR"].mean(),
            "Std_PSNR": grp["PSNR"].std(),
            "Mean_SSIM": grp["SSIM"].mean(),
            "Std_SSIM": grp["SSIM"].std(),
            "N_Runs": len(grp),
        })
    return pd.DataFrame(rows)


def build_fitness_dict(df):
    """Build {(image, K): {algo: [fitness_values]}} from per-run data."""
    result = {}
    for (img, K, algo), grp in df.groupby(["Image", "K", "Algorithm"]):
        key = (img, K)
        if key not in result:
            result[key] = {}
        result[key][algo] = grp["Fitness"].values.tolist()
    return result


def friedman_nemenyi(fitness_dict, algo_names):
    """Friedman test + Nemenyi post-hoc on all scenarios."""
    config_keys = sorted(fitness_dict.keys())
    n_algos = len(algo_names)
    n_configs = len(config_keys)

    rank_matrix = np.zeros((n_configs, n_algos))
    for j, ck in enumerate(config_keys):
        means = [np.mean(fitness_dict[ck].get(a, [0])) for a in algo_names]
        rank_matrix[j, :] = rankdata(means)

    avg_ranks = rank_matrix.mean(axis=0)

    groups = [rank_matrix[:, i] for i in range(n_algos)]
    stat, p_value = friedmanchisquare(*groups)

    q_alpha_005 = {
        2: 1.960, 3: 2.394, 4: 2.639, 5: 2.807,
        6: 2.936, 7: 3.038, 8: 3.124, 9: 3.197, 10: 3.261,
    }
    q_val = q_alpha_005.get(n_algos, 3.261)
    cd = q_val * np.sqrt(n_algos * (n_algos + 1) / (6.0 * n_configs))

    print(f"\n{'='*60}")
    print(f"FRIEDMAN TEST ({n_configs} scenarios, {n_algos} algorithms)")
    print(f"{'='*60}")
    print(f"  Chi-square = {stat:.4f},  p-value = {p_value:.2e}")
    print(f"  Critical Difference (Nemenyi, α=0.05) = {cd:.4f}")
    print(f"\n  Average Ranks (lower = better):")
    rank_order = np.argsort(avg_ranks)
    for idx in rank_order:
        marker = " *** BEST" if idx == rank_order[0] else ""
        print(f"    {algo_names[idx]:>10s}: {avg_ranks[idx]:.3f}{marker}")

    nemenyi_rows = []
    print(f"\n  Pairwise Nemenyi Results (CD = {cd:.3f}):")
    for i in range(n_algos):
        for j in range(i + 1, n_algos):
            diff = abs(avg_ranks[i] - avg_ranks[j])
            sig = "SIG" if diff > cd else "n.s."
            nemenyi_rows.append({
                "Algo_A": algo_names[i], "Algo_B": algo_names[j],
                "Rank_A": round(avg_ranks[i], 3),
                "Rank_B": round(avg_ranks[j], 3),
                "Diff": round(diff, 3),
                "CD": round(cd, 3),
                "Significant": sig,
            })
            if algo_names[i] in ("E-MSSAO", "RIME") or algo_names[j] in ("E-MSSAO", "RIME"):
                print(f"    {algo_names[i]:>10s} vs {algo_names[j]:>10s}: "
                      f"diff={diff:.3f}  {'*** SIG' if diff > cd else 'n.s.'}")

    friedman_data = {
        "chi2": float(stat),
        "p_value": float(p_value),
        "n_scenarios": n_configs,
        "n_algorithms": n_algos,
        "CD": round(cd, 4),
        "avg_ranks": {algo_names[i]: round(float(avg_ranks[i]), 3) for i in range(n_algos)},
    }

    return friedman_data, pd.DataFrame(nemenyi_rows), avg_ranks, cd


def friedman_by_K(fitness_dict, algo_names):
    """Compute Friedman ranks broken down by K value."""
    config_keys = sorted(fitness_dict.keys())
    K_values = sorted(set(k for _, k in config_keys))

    results = {}
    for K in K_values:
        keys_for_K = [ck for ck in config_keys if ck[1] == K]
        n = len(keys_for_K)
        n_algos = len(algo_names)
        rank_matrix = np.zeros((n, n_algos))

        for j, ck in enumerate(keys_for_K):
            means = [np.mean(fitness_dict[ck].get(a, [0])) for a in algo_names]
            rank_matrix[j, :] = rankdata(means)

        avg_ranks = rank_matrix.mean(axis=0)
        results[int(K)] = {algo_names[i]: round(float(avg_ranks[i]), 3) for i in range(n_algos)}

    print(f"\n{'='*60}")
    print("FRIEDMAN RANKS BY K")
    print(f"{'='*60}")
    header = f"{'K':>3s}"
    for a in algo_names:
        header += f"  {a:>8s}"
    print(header)
    print("-" * len(header))
    for K in K_values:
        line = f"{K:>3d}"
        for a in algo_names:
            rank = results[K][a]
            bold = " *" if rank == min(results[K].values()) else "  "
            line += f"  {rank:>6.2f}{bold}"
        print(line)

    return results


def wilcoxon_tests(fitness_dict, algo_names):
    """Wilcoxon rank-sum tests: E-MSSAO and MS-SAO vs all others."""
    config_keys = sorted(fitness_dict.keys())
    our_algos = [a for a in ["E-MSSAO", "MS-SAO"] if a in algo_names]

    all_rows = []
    for our_name in our_algos:
        win, tie, loss = 0, 0, 0
        for ck in config_keys:
            img_name, K = ck
            our_fits = fitness_dict[ck].get(our_name, [])
            if len(our_fits) < 5:
                continue
            for other_name in algo_names:
                if other_name == our_name:
                    continue
                other_fits = fitness_dict[ck].get(other_name, [])
                if len(other_fits) < 5:
                    continue
                _, p_val = ranksums(our_fits, other_fits)
                if p_val >= 0.05:
                    symbol = "="
                    tie += 1
                elif np.mean(our_fits) < np.mean(other_fits):
                    symbol = "+"
                    win += 1
                else:
                    symbol = "-"
                    loss += 1
                all_rows.append({
                    "Our_Algo": our_name, "Image": img_name, "K": K,
                    "vs": other_name, "p_value": round(p_val, 6),
                    "result": symbol,
                    f"{our_name}_mean": round(np.mean(our_fits), 6),
                    "Other_mean": round(np.mean(other_fits), 6),
                })
        total = win + tie + loss
        print(f"\n  {our_name}: {win}W / {tie}T / {loss}L  (total {total} comparisons)")

    return pd.DataFrame(all_rows)


def wilcoxon_by_K(fitness_dict, algo_names):
    """W/T/L breakdown by K for E-MSSAO."""
    config_keys = sorted(fitness_dict.keys())
    K_values = sorted(set(k for _, k in config_keys))

    results = {}
    for K in K_values:
        keys_for_K = [ck for ck in config_keys if ck[1] == K]
        w, t, l_ = 0, 0, 0
        for ck in keys_for_K:
            our = fitness_dict[ck].get("E-MSSAO", [])
            if len(our) < 5:
                continue
            for other_name in algo_names:
                if other_name == "E-MSSAO":
                    continue
                other = fitness_dict[ck].get(other_name, [])
                if len(other) < 5:
                    continue
                _, p = ranksums(our, other)
                if p >= 0.05:
                    t += 1
                elif np.mean(our) < np.mean(other):
                    w += 1
                else:
                    l_ += 1
        results[int(K)] = {"win": w, "tie": t, "loss": l_}

    print(f"\n{'='*60}")
    print("E-MSSAO WIN/TIE/LOSS BY K")
    print(f"{'='*60}")
    total_w, total_t, total_l = 0, 0, 0
    for K in K_values:
        r = results[K]
        print(f"  K={K:>2d}: {r['win']}W / {r['tie']}T / {r['loss']}L")
        total_w += r["win"]
        total_t += r["tie"]
        total_l += r["loss"]
    print(f"  TOTAL: {total_w}W / {total_t}T / {total_l}L  ({total_w+total_t+total_l} comparisons)")

    results["total"] = {"win": total_w, "tie": total_t, "loss": total_l}
    return results


def plot_cd_diagram(algo_names, avg_ranks, cd, out_dir):
    """Plot Critical Difference diagram and save as PNG + PDF."""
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
        fw = "bold" if name == "E-MSSAO" else "normal"
        if idx < half:
            y_text = 0.75 - idx * 0.12
            ax.plot([rank, rank], [1.05, y_text + 0.05], 'k-', linewidth=0.8)
            ax.text(rank - 0.05, y_text, f"{name} ({rank:.2f})",
                    ha="right", va="center", fontsize=9, fontweight=fw)
        else:
            y_text = 0.75 - (idx - half) * 0.12
            ax.plot([rank, rank], [1.05, y_text + 0.05], 'k-', linewidth=0.8)
            ax.text(rank + 0.05, y_text, f"({rank:.2f}) {name}",
                    ha="left", va="center", fontsize=9, fontweight=fw)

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
        ax.hlines(y, lo - 0.05, hi + 0.05, color="gray", linewidth=3, alpha=0.5)

    ax.set_xlabel("Average Rank", fontsize=10)
    ax.set_title("Critical Difference Diagram — Nemenyi Test (α=0.05)\n"
                 "13 images × 5 K values = 65 scenarios", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig_path = out_dir / f"merged_cd_diagram.{ext}"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        print(f"  CD diagram saved: {fig_path}")
    plt.close()


def new_images_summary(fitness_dict, algo_names):
    """Print a focused comparison of E-MSSAO vs RIME on the 3 new images."""
    new_imgs = ["BrainMRI", "Retina", "Satellite"]
    K_values = [5, 10, 15, 20, 25]

    print(f"\n{'='*60}")
    print("E-MSSAO vs RIME ON NEW IMAGES (Mean Fitness)")
    print(f"{'='*60}")
    print(f"{'Image':<12s} {'K':>3s}  {'E-MSSAO':>12s}  {'RIME':>12s}  {'Winner':>10s}")
    print("-" * 55)

    emssao_wins, rime_wins, ties = 0, 0, 0
    for img in new_imgs:
        for K in K_values:
            ck = (img, K)
            if ck not in fitness_dict:
                continue
            e_mean = np.mean(fitness_dict[ck].get("E-MSSAO", [0]))
            r_mean = np.mean(fitness_dict[ck].get("RIME", [0]))
            if abs(e_mean - r_mean) < 1e-6:
                winner = "TIE"
                ties += 1
            elif e_mean < r_mean:
                winner = "E-MSSAO"
                emssao_wins += 1
            else:
                winner = "RIME"
                rime_wins += 1
            print(f"{img:<12s} {K:>3d}  {e_mean:>12.4f}  {r_mean:>12.4f}  {winner:>10s}")

    print(f"\nNew images summary: E-MSSAO wins {emssao_wins}, RIME wins {rime_wins}, Ties {ties}")


def main():
    print("=" * 60)
    print("MERGE & RE-ANALYZE: 13 Images, 65 Scenarios")
    print("=" * 60)

    df_merged = load_and_merge()

    df_summary = compute_summary(df_merged)
    fitness_dict = build_fitness_dict(df_merged)

    df_summary.to_csv(OUT_DIR / "merged_results.csv", index=False)
    df_merged.to_csv(OUT_DIR / "merged_per_run.csv", index=False)
    print(f"\nSaved merged_results.csv ({len(df_summary)} rows)")
    print(f"Saved merged_per_run.csv ({len(df_merged)} rows)")

    friedman_data, df_nemenyi, avg_ranks, cd = friedman_nemenyi(fitness_dict, ALGO_ORDER)
    with open(OUT_DIR / "merged_friedman.json", "w") as f:
        json.dump(friedman_data, f, indent=2)
    df_nemenyi.to_csv(OUT_DIR / "merged_nemenyi.csv", index=False)

    ranks_by_K = friedman_by_K(fitness_dict, ALGO_ORDER)
    with open(OUT_DIR / "friedman_by_K.json", "w") as f:
        json.dump(ranks_by_K, f, indent=2)

    print(f"\n{'='*60}")
    print("WILCOXON RANK-SUM TESTS")
    print(f"{'='*60}")
    df_wilcoxon = wilcoxon_tests(fitness_dict, ALGO_ORDER)
    df_wilcoxon.to_csv(OUT_DIR / "merged_wilcoxon.csv", index=False)

    wtl_by_K = wilcoxon_by_K(fitness_dict, ALGO_ORDER)
    with open(OUT_DIR / "win_tie_loss_by_K.json", "w") as f:
        json.dump(wtl_by_K, f, indent=2)

    new_images_summary(fitness_dict, ALGO_ORDER)

    plot_cd_diagram(ALGO_ORDER, avg_ranks, cd, OUT_DIR)

    print(f"\n{'='*60}")
    print("COMPARISON: ORIGINAL (50 scenarios) vs MERGED (65 scenarios)")
    print(f"{'='*60}")
    try:
        with open(ORIG_DIR / "segmentation_friedman.json") as f:
            orig_friedman = json.load(f)
        print(f"\n  {'Metric':<25s} {'Original (50)':>15s} {'Merged (65)':>15s}")
        print(f"  {'-'*55}")
        for algo in ALGO_ORDER:
            orig_r = orig_friedman["avg_ranks"].get(algo, "N/A")
            new_r = friedman_data["avg_ranks"].get(algo, "N/A")
            delta = ""
            if isinstance(orig_r, (int, float)) and isinstance(new_r, (int, float)):
                d = new_r - orig_r
                delta = f"  ({'+' if d > 0 else ''}{d:.3f})"
            print(f"  {algo:<25s} {str(orig_r):>15s} {str(new_r):>15s}{delta}")

        e_orig = pd.read_csv(ORIG_DIR / "segmentation_wilcoxon.csv")
        e_orig = e_orig[e_orig["Our_Algo"] == "E-MSSAO"]
        orig_w = (e_orig["result"] == "+").sum()
        orig_t = (e_orig["result"] == "=").sum()
        orig_l = (e_orig["result"] == "-").sum()
        new_w = wtl_by_K["total"]["win"]
        new_t = wtl_by_K["total"]["tie"]
        new_l = wtl_by_K["total"]["loss"]
        print(f"\n  E-MSSAO Wilcoxon W/T/L:")
        print(f"    Original: {orig_w}W / {orig_t}T / {orig_l}L")
        print(f"    Merged:   {new_w}W / {new_t}T / {new_l}L")
    except Exception as e:
        print(f"  Could not compare with original: {e}")

    print(f"\n{'='*60}")
    print("ALL OUTPUTS SAVED TO:", OUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
