"""
R2-3b: Parameter sensitivity analysis grouped by image type.
Merges original (10 images) + new (3 images) sensitivity data,
groups by image characteristics, and analyzes parameter robustness.

Image groups (addressing reviewer's question about "high-contrast vs low-contrast"):
  Group A - High contrast / simple structure:
    Airplane, Cameraman, Coins, Coffee, Brick
  Group B - Low contrast / complex structure:
    Astronaut, Chelsea, Moon, BrainMRI, Retina
  Group C - High texture / rich detail:
    Baboon, HubbleDF, Satellite

Outputs:
  - sensitivity_grouped.csv
  - sensitivity_grouped_analysis.txt
  - fig6_sensitivity_grouped.pdf / .png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = Path(__file__).resolve().parent / "results"

GROUPS = {
    "High contrast": ["Airplane", "Cameraman", "Coins", "Coffee", "Brick"],
    "Low contrast": ["Astronaut", "Chelsea", "Moon", "BrainMRI", "Retina"],
    "High texture": ["Baboon", "HubbleDF", "Satellite"],
}

PARAM_INFO = {
    "sigma": {
        "label": r"Smoothing width $\sigma$",
        "values": [1.0, 3.0, 5.0, 7.0, 10.0],
        "default": 5.0,
    },
    "perturbation_init": {
        "label": r"Init perturbation $\sigma_{\mathrm{init}}$",
        "values": [0.5, 1.0, 3.0, 5.0, 10.0],
        "default": 3.0,
    },
    "perturbation_escape": {
        "label": r"Escape perturbation $\sigma_{\mathrm{esc}}$",
        "values": [0.5, 1.0, 2.0, 4.0, 8.0],
        "default": 2.0,
    },
}

GROUP_COLORS = {
    "High contrast": "#4A90D9",
    "Low contrast": "#E74C3C",
    "High texture": "#2E8B57",
}
GROUP_MARKERS = {
    "High contrast": "o",
    "Low contrast": "s",
    "High texture": "^",
}


def load_and_merge():
    orig = pd.read_csv(PROJECT_ROOT / "experiments/results/sensitivity_results.csv")
    new = pd.read_csv(PROJECT_ROOT / "revision/results/new_images_sensitivity.csv")

    common_cols = ["Parameter", "Value", "Image", "K", "Mean_Fitness", "Std_Fitness", "Time_s"]
    orig = orig[common_cols]
    new = new[common_cols]

    df = pd.concat([orig, new], ignore_index=True)
    print(f"Merged sensitivity data: {len(orig)} + {len(new)} = {len(df)} rows")
    print(f"Images ({len(df['Image'].unique())}): {sorted(df['Image'].unique())}")
    return df


def assign_group(image_name):
    for group, members in GROUPS.items():
        if image_name in members:
            return group
    return "Unknown"


def analyze(df):
    df["Group"] = df["Image"].apply(assign_group)

    print("\n" + "=" * 70)
    print("PARAMETER SENSITIVITY GROUPED BY IMAGE TYPE")
    print("=" * 70)

    results = []

    for param_name, pinfo in PARAM_INFO.items():
        print(f"\n--- {pinfo['label']} ---")
        param_df = df[df["Parameter"] == param_name]

        for group_name in GROUPS:
            group_df = param_df[param_df["Group"] == group_name]
            print(f"\n  {group_name} ({len(GROUPS[group_name])} images):")

            for val in pinfo["values"]:
                val_df = group_df[group_df["Value"] == val]
                mean_fit = val_df["Mean_Fitness"].mean()
                std_across = val_df["Mean_Fitness"].std()
                marker = " ← default" if val == pinfo["default"] else ""
                print(f"    {param_name}={val:>5.1f}: avg_fitness={mean_fit:.4f} "
                      f"(std_across_imgs={std_across:.4f}){marker}")

                results.append({
                    "Parameter": param_name,
                    "Value": val,
                    "Group": group_name,
                    "Mean_Fitness": round(mean_fit, 6),
                    "Std_Across_Images": round(std_across, 6),
                    "N_Images": len(GROUPS[group_name]),
                    "Is_Default": val == pinfo["default"],
                })

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUT_DIR / "sensitivity_grouped.csv", index=False)

    # Per-group: range of fitness across all parameter values
    print("\n" + "=" * 70)
    print("ROBUSTNESS SUMMARY (fitness range across all param values)")
    print("=" * 70)

    summary_lines = []
    for param_name, pinfo in PARAM_INFO.items():
        print(f"\n  {pinfo['label']}:")
        for group_name in GROUPS:
            grp = results_df[(results_df["Parameter"] == param_name) &
                             (results_df["Group"] == group_name)]
            fit_range = grp["Mean_Fitness"].max() - grp["Mean_Fitness"].min()
            best_val = grp.loc[grp["Mean_Fitness"].idxmin(), "Value"]
            default_fit = grp[grp["Is_Default"]]["Mean_Fitness"].values[0]
            best_fit = grp["Mean_Fitness"].min()
            gap = abs(default_fit - best_fit)
            print(f"    {group_name:>15s}: range={fit_range:.4f}, "
                  f"best_at={best_val}, default_gap={gap:.4f}")
            summary_lines.append(
                f"{param_name} | {group_name}: range={fit_range:.4f}, "
                f"best_at={best_val}, default_gap={gap:.4f}"
            )

    # Optimal parameter per group
    print("\n" + "=" * 70)
    print("OPTIMAL PARAMETER VALUES PER GROUP")
    print("=" * 70)
    print(f"\n  {'Parameter':<25s}", end="")
    for g in GROUPS:
        print(f"  {g:>15s}", end="")
    print("  Consistent?")
    print("  " + "-" * 80)

    consistent_count = 0
    for param_name, pinfo in PARAM_INFO.items():
        print(f"  {pinfo['label']:<25s}", end="")
        best_vals = []
        for group_name in GROUPS:
            grp = results_df[(results_df["Parameter"] == param_name) &
                             (results_df["Group"] == group_name)]
            best_val = grp.loc[grp["Mean_Fitness"].idxmin(), "Value"]
            best_vals.append(best_val)
            print(f"  {best_val:>15.1f}", end="")

        if len(set(best_vals)) == 1:
            print("  YES (identical)")
            consistent_count += 1
        elif max(best_vals) - min(best_vals) <= pinfo["values"][1] - pinfo["values"][0]:
            print("  ~YES (adjacent)")
            consistent_count += 1
        else:
            print("  No (differs)")

    # Assess robustness by magnitude rather than nominal best
    max_ranges = {}
    max_gaps = {}
    for param_name in PARAM_INFO:
        prdf = results_df[results_df["Parameter"] == param_name]
        ranges = []
        gaps = []
        for group_name in GROUPS:
            grp = prdf[prdf["Group"] == group_name]
            ranges.append(grp["Mean_Fitness"].max() - grp["Mean_Fitness"].min())
            default_fit = grp[grp["Is_Default"]]["Mean_Fitness"].values[0]
            best_fit = grp["Mean_Fitness"].min()
            gaps.append(abs(default_fit - best_fit))
        max_ranges[param_name] = max(ranges)
        max_gaps[param_name] = max(gaps)

    overall_max_range = max(max_ranges.values())
    overall_max_gap = max(max_gaps.values())
    avg_fitness = abs(results_df["Mean_Fitness"].mean())
    pct_range = overall_max_range / avg_fitness * 100
    pct_gap = overall_max_gap / avg_fitness * 100

    print(f"\n  Max fitness range across any param/group: {overall_max_range:.4f} "
          f"({pct_range:.2f}% of avg |fitness|={avg_fitness:.2f})")
    print(f"  Max default-vs-best gap across any param/group: {overall_max_gap:.4f} "
          f"({pct_gap:.2f}%)")

    if pct_range < 1.0:
        conclusion = (
            f"All three parameters exhibit excellent robustness across image types. "
            f"The maximum fitness variation across the entire parameter range is only "
            f"{overall_max_range:.4f} ({pct_range:.2f}%), and the default values deviate "
            f"from per-group optima by at most {overall_max_gap:.4f} ({pct_gap:.2f}%). "
            f"This confirms that E-MSSAO does not require task-specific hyperparameter "
            f"tuning for different image types."
        )
    else:
        conclusion = (
            f"Parameters show moderate sensitivity to image type (max range "
            f"{pct_range:.2f}%). Adaptive parameter selection could improve performance."
        )

    print(f"\n  CONCLUSION: {conclusion}")

    # Also check: normalized per-group ranges for paper
    print("\n  Per-parameter normalized robustness:")
    for param_name, pinfo in PARAM_INFO.items():
        prdf = results_df[results_df["Parameter"] == param_name]
        for group_name in GROUPS:
            grp = prdf[prdf["Group"] == group_name]
            fit_range = grp["Mean_Fitness"].max() - grp["Mean_Fitness"].min()
            group_avg = abs(grp["Mean_Fitness"].mean())
            pct = fit_range / group_avg * 100
            print(f"    {param_name:>22s} | {group_name:>15s}: "
                  f"range={fit_range:.4f} ({pct:.3f}%)")

    # Save analysis text
    with open(OUT_DIR / "sensitivity_grouped_analysis.txt", "w", encoding="utf-8") as f:
        f.write("PARAMETER SENSITIVITY ANALYSIS BY IMAGE TYPE\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Dataset: 13 images, 3 parameters, 5 values each\n")
        f.write(f"Groups: High contrast (5 imgs), Low contrast (5 imgs), High texture (3 imgs)\n\n")
        f.write(f"Max fitness range: {overall_max_range:.4f} ({pct_range:.2f}%)\n")
        f.write(f"Max default gap: {overall_max_gap:.4f} ({pct_gap:.2f}%)\n\n")
        f.write(f"Conclusion: {conclusion}\n\n")
        f.write("Per-group details:\n")
        for line in summary_lines:
            f.write("  " + line + "\n")

    return results_df


def plot_grouped(results_df):
    """Generate a 1×3 subplot figure using Δf (deviation from default)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    for idx, (param_name, pinfo) in enumerate(PARAM_INFO.items()):
        ax = axes[idx]
        param_df = results_df[results_df["Parameter"] == param_name]

        # Compute default fitness for each group and overall
        default_fits = {}
        for group_name in GROUPS:
            grp = param_df[(param_df["Group"] == group_name) &
                           (param_df["Is_Default"])]
            default_fits[group_name] = grp["Mean_Fitness"].values[0]

        overall_default = param_df[param_df["Is_Default"]]["Mean_Fitness"].mean()

        # Plot percentage deviation: (f - f_default) / |f_default| * 100
        for group_name in GROUPS:
            grp = param_df[param_df["Group"] == group_name].sort_values("Value")
            pct = (grp["Mean_Fitness"].values - default_fits[group_name]) / abs(default_fits[group_name]) * 100
            ax.plot(grp["Value"], pct,
                    color=GROUP_COLORS[group_name],
                    marker=GROUP_MARKERS[group_name],
                    markersize=5, linewidth=1.5,
                    label=f"{group_name} ({default_fits[group_name]:.2f})")

        # Overall average percentage deviation
        overall = param_df.groupby("Value")["Mean_Fitness"].mean().reset_index()
        pct_overall = (overall["Mean_Fitness"].values - overall_default) / abs(overall_default) * 100
        ax.plot(overall["Value"], pct_overall,
                color="black", linestyle="--", linewidth=1.8,
                marker="D", markersize=4,
                label=f"Overall ({overall_default:.2f})")

        ax.axhline(y=0, color="gray", linestyle="-", alpha=0.3, linewidth=0.8)
        ax.axvline(x=pinfo["default"], color="gray", linestyle=":", alpha=0.6)

        ax.set_xlabel(pinfo["label"], fontsize=8)
        if idx == 0:
            ax.set_ylabel("Deviation from default (%)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        if idx == 2:
            ax.legend(fontsize=6, loc="best")

    plt.suptitle("Parameter Sensitivity by Image Type (13 images, 65 scenarios)",
                 fontsize=10, y=1.02)
    plt.tight_layout()

    for ext in ("png", "pdf"):
        p = OUT_DIR / f"fig6_sensitivity_grouped.{ext}"
        plt.savefig(p, dpi=300, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close()


def main():
    df = load_and_merge()
    results_df = analyze(df)
    plot_grouped(results_df)

    print(f"\nAll outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
