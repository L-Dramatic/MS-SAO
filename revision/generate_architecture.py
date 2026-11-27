"""
Generate E-MSSAO architecture flowchart for the paper.
Three-color scheme: SAO (blue), MS-SAO (green), E-MSSAO (red).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "results"

C_SAO = "#3B7DD8"
C_MSSAO = "#2E8B57"
C_EMSSAO = "#D32F2F"
C_BG_SAO = "#DCEAF8"
C_BG_MSSAO = "#D5EED5"
C_BG_EMSSAO = "#F8D7DA"
C_NEUTRAL = "#555555"
C_NEUTRAL_BG = "#F0F0F0"


def rbox(ax, cx, cy, w, h, text, ec, fc, fs=7.5, bold=False, lw=1.3):
    ax.add_patch(FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.06", lw=lw,
        ec=ec, fc=fc, zorder=2
    ))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#1a1a1a",
            zorder=3, linespacing=1.25)


def diamond(ax, cx, cy, w, h, text, ec, fc, fs=7):
    pts = np.array([(cx, cy+h/2), (cx+w/2, cy), (cx, cy-h/2), (cx-w/2, cy)])
    ax.add_patch(plt.Polygon(pts, closed=True, lw=1.3, ec=ec, fc=fc, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color="#1a1a1a", zorder=3)


def arr(ax, x1, y1, x2, y2, c=C_NEUTRAL, lw=1.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=lw), zorder=1)


def main():
    fig, ax = plt.subplots(figsize=(6.8, 9.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ===== TITLE =====
    ax.text(0.5, 0.985, "E-MSSAO Architecture Flowchart",
            ha="center", fontsize=12, fontweight="bold")

    # ===== INPUT =====
    rbox(ax, 0.5, 0.955, 0.60, 0.025,
         "Input: image → histogram $h$,  dim $K$,  pop $N$,  $T_{max}$",
         C_NEUTRAL, C_NEUTRAL_BG, 7)
    arr(ax, 0.5, 0.9425, 0.5, 0.925)

    # ===== INITIALIZATION PHASE =====
    # Dashed border
    ax.add_patch(FancyBboxPatch(
        (0.03, 0.82), 0.94, 0.10,
        boxstyle="round,pad=0.008", lw=1, ls="--",
        ec="#AAAAAA", fc="#FAFCFF", zorder=0
    ))
    ax.text(0.06, 0.915, "Initialization Phase", fontsize=7.5,
            fontstyle="italic", color="#777")

    # Three pools side by side
    y_p = 0.895
    rbox(ax, 0.16, y_p, 0.20, 0.030, "Tent-QOBL\n($N$ indiv.)", C_MSSAO, C_BG_MSSAO, 6.5)
    rbox(ax, 0.42, y_p, 0.20, 0.030, "QOBL\n($N$ indiv.)", C_MSSAO, C_BG_MSSAO, 6.5)
    rbox(ax, 0.74, y_p, 0.26, 0.030, "Histogram-Guided [C1]\n($N$ indiv.)", C_EMSSAO, C_BG_EMSSAO, 6.5)

    # Merge arrows → select best
    y_sel = 0.855
    for xp in [0.16, 0.42, 0.74]:
        arr(ax, xp, y_p - 0.015, 0.5, y_sel + 0.013)
    rbox(ax, 0.5, y_sel, 0.42, 0.025,
         "Evaluate $3N$ individuals → keep best $N$", C_NEUTRAL, C_NEUTRAL_BG, 7)

    # Sorted repair (init)
    y_sr0 = 0.825
    arr(ax, 0.5, y_sel - 0.013, 0.5, y_sr0 + 0.012)
    rbox(ax, 0.5, y_sr0, 0.32, 0.022, "Sorted Threshold Repair [C2]", C_EMSSAO, C_BG_EMSSAO, 7, bold=True)

    # ===== ITERATION LOOP =====
    y_lt = 0.785
    y_lb = 0.185
    ax.add_patch(FancyBboxPatch(
        (0.03, y_lb), 0.94, y_lt - y_lb,
        boxstyle="round,pad=0.008", lw=1.5, ls="-",
        ec="#888", fc="#F8F8F8", alpha=0.35, zorder=0
    ))
    ax.text(0.06, y_lt - 0.005, "Iteration Loop  ($t = 1$ to $T_{max}$)",
            fontsize=7.5, fontstyle="italic", fontweight="bold", color="#555")

    arr(ax, 0.5, y_sr0 - 0.011, 0.5, y_lt - 0.005)

    # Split
    y_sp = 0.755
    rbox(ax, 0.5, y_sp, 0.52, 0.025,
         "Split: $N_1$ (exploration) + $N_2$ (exploitation)", C_SAO, C_BG_SAO, 7)

    # Branch labels
    y_bl = 0.722
    arr(ax, 0.32, y_sp - 0.013, 0.25, y_bl)
    arr(ax, 0.68, y_sp - 0.013, 0.78, y_bl)

    ax.text(0.25, y_bl + 0.008, "Exploration ($N_1$)", fontsize=6.5,
            ha="center", color=C_SAO, fontweight="bold")
    ax.text(0.78, y_bl + 0.008, "Exploitation ($N_2$)", fontsize=6.5,
            ha="center", color=C_SAO, fontweight="bold")

    # --- Exploration: stagnation diamond ---
    y_d = 0.68
    diamond(ax, 0.25, y_d, 0.21, 0.045, "Stagnation?", C_MSSAO, C_BG_MSSAO, 7)
    arr(ax, 0.25, y_bl - 0.003, 0.25, y_d + 0.023)

    # Yes → escape operators
    y_esc = 0.605
    ax.text(0.115, y_d - 0.005, "Yes", fontsize=6, color=C_MSSAO, fontweight="bold")
    arr(ax, 0.145, y_d, 0.145, y_esc + 0.028, c=C_MSSAO)

    # Escape operators sub-box
    ax.add_patch(FancyBboxPatch(
        (0.025, y_esc - 0.028), 0.315, 0.055,
        boxstyle="round,pad=0.005", lw=0.8, ls="-",
        ec="#AAA", fc="#FAFAFA", zorder=1
    ))
    ax.text(0.183, y_esc + 0.022, "Escape (credit-based selection):",
            fontsize=5.5, ha="center", color="#777", fontstyle="italic")

    y_eo = y_esc - 0.003
    rbox(ax, 0.065, y_eo, 0.065, 0.023, "Lévy\nflight", C_MSSAO, C_BG_MSSAO, 5.5)
    rbox(ax, 0.155, y_eo, 0.065, 0.023, "DE\nmutation", C_MSSAO, C_BG_MSSAO, 5.5)
    rbox(ax, 0.268, y_eo, 0.095, 0.023, "Valley-jump\n[C1]", C_EMSSAO, C_BG_EMSSAO, 5.5, bold=True)

    # No → SAO exploration
    y_sao_e = 0.618
    ax.text(0.365, y_d + 0.005, "No", fontsize=6, color=C_SAO, fontweight="bold")
    arr(ax, 0.355, y_d, 0.43, y_sao_e + 0.015, c=C_SAO)
    rbox(ax, 0.43, y_sao_e, 0.13, 0.028, "SAO\nexploration", C_SAO, C_BG_SAO, 6.5)

    # --- Exploitation box ---
    y_exp = 0.665
    rbox(ax, 0.78, y_exp, 0.19, 0.035, "SAO exploitation\noperator", C_SAO, C_BG_SAO, 7)

    # Merge all three → sorted repair
    y_merge = 0.545
    arr(ax, 0.183, y_esc - 0.028, 0.35, y_merge + 0.013)
    arr(ax, 0.43, y_sao_e - 0.014, 0.43, y_merge + 0.013)
    arr(ax, 0.78, y_exp - 0.018, 0.65, y_merge + 0.013)

    rbox(ax, 0.5, y_merge, 0.32, 0.025, "Sorted Threshold Repair [C2]", C_EMSSAO, C_BG_EMSSAO, 7, bold=True)

    # Evaluate
    y_ev = 0.505
    arr(ax, 0.5, y_merge - 0.013, 0.5, y_ev + 0.012)
    rbox(ax, 0.5, y_ev, 0.35, 0.022, "Evaluate fitness → Greedy update", C_NEUTRAL, C_NEUTRAL_BG, 7)

    # Credit update
    y_cr = 0.47
    arr(ax, 0.5, y_ev - 0.011, 0.5, y_cr + 0.011)
    rbox(ax, 0.5, y_cr, 0.40, 0.022, "Update escape credits + stagnation counter", C_MSSAO, C_BG_MSSAO, 7)

    # Greedy local refinement
    y_lr = 0.425
    arr(ax, 0.5, y_cr - 0.011, 0.5, y_lr + 0.015)
    rbox(ax, 0.5, y_lr, 0.50, 0.030,
         "Greedy Local Refinement on $\\mathbf{x}_{best}$ [C3]\n(±1, ±2 gray levels, coordinate-wise)",
         C_EMSSAO, C_BG_EMSSAO, 7, bold=True)

    # Convergence check
    y_cc = 0.37
    arr(ax, 0.5, y_lr - 0.015, 0.5, y_cc + 0.02)
    diamond(ax, 0.5, y_cc, 0.18, 0.035, "$t < T_{max}$?", C_NEUTRAL, C_NEUTRAL_BG, 7)

    # Yes → loop back
    ax.text(0.605, y_cc + 0.005, "Yes", fontsize=6, color="#666", fontweight="bold")
    # Draw loop-back with manual line segments
    x_r = 0.93
    ax.plot([0.59, x_r, x_r, 0.5], [y_cc, y_cc, y_sp, y_sp],
            color="#999", lw=1, ls="-", zorder=1, clip_on=False)
    ax.annotate("", xy=(0.76, y_sp), xytext=(x_r, y_sp),
                arrowprops=dict(arrowstyle="-|>", color="#999", lw=1), zorder=1)

    # No → output
    y_out = 0.305
    ax.text(0.5, y_cc - 0.023, "No", fontsize=6, color="#666", ha="center", fontweight="bold")
    arr(ax, 0.5, y_cc - 0.018, 0.5, y_out + 0.013)

    # ===== OUTPUT =====
    rbox(ax, 0.5, y_out, 0.48, 0.025,
         "Return best threshold vector $\\mathbf{t}^*$ and fitness $f^*$",
         C_NEUTRAL, "#E8E8E8", 7.5, bold=True)

    # ===== LEGEND =====
    y_leg = 0.14
    ax.text(0.5, y_leg + 0.04, "Color Legend", ha="center", fontsize=8, fontweight="bold", color="#444")

    items = [
        (C_SAO, C_BG_SAO, "SAO original operators"),
        (C_MSSAO, C_BG_MSSAO, "MS-SAO general-purpose enhancements"),
        (C_EMSSAO, C_BG_EMSSAO, "E-MSSAO domain-specific strategies"),
    ]
    for i, (ec, fc, label) in enumerate(items):
        y_i = y_leg + 0.01 - i * 0.025
        ax.add_patch(FancyBboxPatch(
            (0.18, y_i - 0.008), 0.08, 0.016,
            boxstyle="round,pad=0.003", lw=1.2, ec=ec, fc=fc, zorder=2
        ))
        ax.text(0.28, y_i, label, fontsize=6.5, va="center", color="#333")

    # Challenges footnote
    ax.text(0.5, 0.05,
            "[C1] Blind initialization     [C2] Permutation redundancy     [C3] Near-optimal plateaus",
            ha="center", fontsize=6.5, color="#888", fontstyle="italic")

    plt.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    for ext in ("png", "pdf"):
        p = OUT_DIR / f"fig5_architecture.{ext}"
        plt.savefig(p, dpi=300, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close()


if __name__ == "__main__":
    main()
