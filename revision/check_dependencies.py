"""Check data coverage of ablation and sensitivity experiments."""
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

print("=== ABLATION DATA COVERAGE ===")
ab = pd.read_csv(PROJECT_ROOT / "experiments/results/ablation_results.csv")
ab_imgs = sorted(ab["Image"].unique())
print(f"Images ({len(ab_imgs)}): {ab_imgs}")
print(f"Variants: {sorted(ab['Algorithm'].unique())}")
print(f"K values: {sorted(ab['K'].unique())}")
print(f"Total rows: {len(ab)}")

# Time by variant and K
print("\nAvg Time(s) by variant and K:")
pivot = ab.pivot_table(values="Time_s", index="Algorithm", columns="K", aggfunc="mean")
print(pivot.round(1).to_string())

print("\n=== SENSITIVITY DATA COVERAGE ===")
se = pd.read_csv(PROJECT_ROOT / "experiments/results/sensitivity_results.csv")
se_imgs = sorted(se["Image"].unique())
print(f"Images ({len(se_imgs)}): {se_imgs}")
print(f"Parameters: {sorted(se['Parameter'].unique())}")
print(f"K values: {sorted(se['K'].unique())}")
print(f"Total rows: {len(se)}")
for p in sorted(se["Parameter"].unique()):
    vals = sorted(se[se["Parameter"] == p]["Value"].unique())
    print(f"  {p}: {vals}")

print("\n=== MISSING: NEW IMAGES NOT IN ABLATION/SENSITIVITY ===")
new_imgs = {"BrainMRI", "Retina", "Satellite"}
missing_ab = new_imgs - set(ab_imgs)
missing_se = new_imgs - set(se_imgs)
print(f"Ablation missing: {missing_ab if missing_ab else 'None'}")
print(f"Sensitivity missing: {missing_se if missing_se else 'None'}")

if missing_se:
    print("\n*** WARNING: Sensitivity experiment does NOT cover new images.")
    print("    R2-3b asks about parameter robustness across image TYPES.")
    print("    Without sensitivity data on medical/remote-sensing images,")
    print("    we cannot fully answer whether parameters need adjustment")
    print("    for different image types.")
    print("    RECOMMENDATION: Run sensitivity on 3 new images (quick, ~20 min)")

if missing_ab:
    print("\n    Ablation missing new images is LESS critical since R2-1")
    print("    is about algorithm structure, not image-specific.")
    print("    But having data would strengthen the argument.")
