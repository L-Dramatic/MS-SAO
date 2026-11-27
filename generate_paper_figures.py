"""
Generate high-quality paper figures for E-MSSAO paper.
All figures saved to paper/mine/ folder.

Fig. 1: Critical Difference (CD) diagram
Fig. 2: Convergence curves (2x2 grid, selected scenarios)
Fig. 3: Parameter sensitivity (3 subplots, zoomed)
Fig. 4: Visual segmentation comparison (multi-algorithm grid)
"""

import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 7.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.2,
    'lines.markersize': 4,
})

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "paper" / "mine"
RESULTS_DIR = BASE_DIR / "experiments" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALGO_COLORS = {
    'E-MSSAO': '#D62728',
    'RIME':    '#1F77B4',
    'PSO':     '#2CA02C',
    'EO':      '#FF7F0E',
    'HHO':     '#9467BD',
    'SSA':     '#8C564B',
    'SAO':     '#E377C2',
    'MS-SAO':  '#7F7F7F',
    'GWO':     '#BCBD22',
    'WOA':     '#17BECF',
}

ALGO_MARKERS = {
    'E-MSSAO': 'o',
    'RIME':    's',
    'PSO':     '^',
    'EO':      'D',
    'HHO':     'v',
    'SSA':     'P',
    'SAO':     'X',
    'MS-SAO':  'p',
    'GWO':     '*',
    'WOA':     'h',
}

ALGO_ORDER = ['E-MSSAO', 'RIME', 'PSO', 'EO', 'SSA', 'HHO', 'SAO', 'MS-SAO', 'GWO', 'WOA']


# ============================================================
# Fig. 1: Critical Difference Diagram
# ============================================================
def generate_fig1():
    print("Generating Fig. 1: CD diagram (Demsar style)...")

    ranks = {
        'RIME': 1.87, 'E-MSSAO': 2.27, 'PSO': 3.93,
        'EO': 5.91, 'SSA': 6.07, 'SAO': 6.39,
        'MS-SAO': 6.63, 'HHO': 6.72, 'WOA': 7.50, 'GWO': 7.71,
    }
    cd = 1.97
    sorted_algos = sorted(ranks.items(), key=lambda x: x[1])
    n = len(sorted_algos)

    half = n // 2
    left_algos = sorted_algos[:half]   # top 5 → drawn above axis, labels on left
    right_algos = sorted_algos[half:]  # bottom 5 → drawn below axis, labels on right

    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    ax.set_xlim(0.5, 10.8)
    ax.set_ylim(-0.55, 0.62)

    y_axis = 0.0
    ax.plot([1, 10], [y_axis, y_axis], 'k-', linewidth=1.2, zorder=2)
    for r in range(1, 11):
        ax.plot([r, r], [y_axis - 0.02, y_axis + 0.02], 'k-', linewidth=1.0, zorder=2)
        ax.text(r, y_axis + 0.035, str(r), ha='center', va='bottom', fontsize=8.5)

    # CD bar at top
    cd_y = 0.52
    ax.plot([1, 1 + cd], [cd_y, cd_y], 'k-', linewidth=2.0)
    ax.plot([1, 1], [cd_y - 0.02, cd_y + 0.02], 'k-', linewidth=2.0)
    ax.plot([1 + cd, 1 + cd], [cd_y - 0.02, cd_y + 0.02], 'k-', linewidth=2.0)
    ax.text(1 + cd / 2, cd_y + 0.035, f'CD = {cd}', ha='center', va='bottom',
            fontsize=9.5, fontweight='bold')

    # Upper side (better-ranked algorithms): draw lines going up, labels on left
    for i, (name, rank) in enumerate(left_algos):
        y_label = 0.12 + i * 0.08
        is_ours = (name == 'E-MSSAO')
        weight = 'bold' if is_ours else 'normal'
        color = '#D62728' if is_ours else 'black'

        ax.plot([rank, rank], [y_axis, y_label - 0.01], color='k', linewidth=0.7, zorder=1)
        ax.plot([rank, 0.7], [y_label, y_label], color='k', linewidth=0.7, zorder=1)
        ax.plot(rank, y_axis, 'k.', markersize=5, zorder=3)

        label = f'{name} ({rank:.2f})'
        ax.text(0.65, y_label, label, ha='right', va='center',
                fontsize=9, fontweight=weight, color=color)

    # Lower side (worse-ranked algorithms): draw lines going down, labels on right
    for i, (name, rank) in enumerate(right_algos):
        y_label = -0.12 - i * 0.08
        ax.plot([rank, rank], [y_axis, y_label + 0.01], color='k', linewidth=0.7, zorder=1)
        ax.plot([rank, 10.3], [y_label, y_label], color='k', linewidth=0.7, zorder=1)
        ax.plot(rank, y_axis, 'k.', markersize=5, zorder=3)

        label = f'{name} ({rank:.2f})'
        ax.text(10.35, y_label, label, ha='left', va='center', fontsize=9)

    # Group bars: connect algorithms with rank difference < CD
    # Find maximal cliques
    groups_upper = []
    groups_lower = []

    # Check pairs within each side
    for i in range(n):
        for j in range(i + 1, n):
            r1 = sorted_algos[i][1]
            r2 = sorted_algos[j][1]
            if r2 - r1 < cd:
                if i < half and j < half:
                    groups_upper.append((r1, r2))
                elif i < half and j >= half:
                    pass  # cross-group: use thick line on axis
                else:
                    groups_lower.append((r1, r2))

    # Merge into maximal spans
    def merge_spans(pairs):
        if not pairs:
            return []
        spans = []
        for r1, r2 in pairs:
            merged = False
            for s in spans:
                if r1 <= s[1] and r2 >= s[0]:
                    s[0] = min(s[0], r1)
                    s[1] = max(s[1], r2)
                    merged = True
                    break
            if not merged:
                spans.append([r1, r2])
        return spans

    # Overall groups (across both sides)
    all_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            r1 = sorted_algos[i][1]
            r2 = sorted_algos[j][1]
            if r2 - r1 < cd:
                all_pairs.append((r1, r2))

    merged_groups = merge_spans(all_pairs)

    # Draw group bars as thick lines above/below the axis
    bar_offsets = [0.065, 0.085, 0.105]
    for gi, (r1, r2) in enumerate(merged_groups):
        offset = bar_offsets[gi] if gi < len(bar_offsets) else 0.065 + gi * 0.02
        # Draw above if group contains top-ranked, below if contains bottom-ranked
        if r1 <= sorted_algos[half - 1][1]:
            y_bar = y_axis + offset
        else:
            y_bar = y_axis - offset
        ax.plot([r1, r2], [y_bar, y_bar], color='#333333', linewidth=3.0,
                solid_capstyle='round', zorder=2, alpha=0.7)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([])

    plt.savefig(OUT_DIR / 'fig1_cd_diagram.png', dpi=300)
    plt.savefig(OUT_DIR / 'fig1_cd_diagram.pdf')
    plt.close()
    print("  -> Saved fig1_cd_diagram.png/pdf")


# ============================================================
# Fig. 2: Convergence Curves (2x2 grid)
# ============================================================
def generate_fig2():
    print("Generating Fig. 2: Convergence curves...")

    with open(RESULTS_DIR / 'segmentation_convergence.json') as f:
        conv_data = json.load(f)

    scenarios = [
        ('Cameraman', 15), ('Baboon', 15),
        ('Cameraman', 25), ('Baboon', 25),
    ]

    show_algos = ['E-MSSAO', 'RIME', 'PSO', 'EO', 'HHO', 'SAO']

    fig, axes = plt.subplots(2, 2, figsize=(7, 5.5))
    axes = axes.flatten()

    for idx, (img, K) in enumerate(scenarios):
        ax = axes[idx]
        for algo in show_algos:
            key = f"{img}_K{K}_{algo}"
            if key not in conv_data:
                continue
            curve = conv_data[key]
            iters = range(len(curve))
            lw = 2.0 if algo == 'E-MSSAO' else (1.5 if algo == 'RIME' else 1.0)
            ls = '-' if algo in ('E-MSSAO', 'RIME', 'PSO') else '--'
            alpha = 1.0 if algo in ('E-MSSAO', 'RIME') else 0.8
            ax.plot(iters, curve, color=ALGO_COLORS[algo],
                    linewidth=lw, linestyle=ls, alpha=alpha, label=algo)

        ax.set_title(f'{img}, $K={K}$', fontsize=10, fontweight='bold')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Fitness')
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.tick_params(axis='both', which='major', labelsize=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=6,
               fontsize=8, frameon=True, fancybox=False, edgecolor='gray',
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(OUT_DIR / 'fig2_convergence.png', dpi=300)
    plt.savefig(OUT_DIR / 'fig2_convergence.pdf')
    plt.close()
    print("  -> Saved fig2_convergence.png/pdf")


# ============================================================
# Fig. 3: Parameter Sensitivity (1 figure, 3 subplots)
# ============================================================
def generate_fig3():
    print("Generating Fig. 3: Sensitivity analysis...")

    sens_file = RESULTS_DIR / 'sensitivity_raw_output.txt'
    text = sens_file.read_text(encoding='utf-8')

    import re

    params_info = {
        'sigma': {'values': [1, 3, 5, 7, 10], 'default': 5,
                  'label': r'$\sigma$ (smoothing width)',
                  'short': r'$\sigma$'},
        'perturbation_init': {'values': [0.5, 1.0, 3.0, 5.0, 10.0], 'default': 3.0,
                              'label': r'$\sigma_{init}$ (init. perturbation)',
                              'short': r'$\sigma_{init}$'},
        'perturbation_escape': {'values': [0.5, 1.0, 2.0, 4.0, 8.0], 'default': 2.0,
                                'label': r'$\sigma_{esc}$ (escape perturbation)',
                                'short': r'$\sigma_{esc}$'},
    }

    overall_pattern = re.compile(r'>>\s+Overall:\s+fit=([-\d.]+)\s+PSNR=([\d.]+)\s+SSIM=([\d.]+)')
    overalls = overall_pattern.findall(text)

    results = {}
    idx = 0
    for param_name in ['sigma', 'perturbation_init', 'perturbation_escape']:
        info = params_info[param_name]
        fits = []
        for v in info['values']:
            if idx < len(overalls):
                fits.append(float(overalls[idx][0]))
                idx += 1
        results[param_name] = fits

    # Unified y-axis range across all subplots
    all_fits = [f for flist in results.values() for f in flist]
    global_min = min(all_fits)
    global_max = max(all_fits)
    margin = (global_max - global_min) * 1.5
    y_lo = global_min - margin
    y_hi = global_max + margin

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8), sharey=True)

    param_names = ['sigma', 'perturbation_init', 'perturbation_escape']
    subplot_labels = ['(a)', '(b)', '(c)']

    for i, param_name in enumerate(param_names):
        ax = axes[i]
        info = params_info[param_name]
        vals = info['values']
        fits = results[param_name]
        xs = range(len(vals))

        if not fits:
            continue

        # Light colored band showing the range
        fit_min, fit_max = min(fits), max(fits)
        ax.axhspan(fit_min, fit_max, color='#D62728', alpha=0.08, zorder=0)

        # Main line
        ax.plot(xs, fits, '-', color='#D62728', linewidth=1.8, zorder=2)

        # Non-default points (hollow)
        default_idx = vals.index(info['default'])
        for j, (x, f) in enumerate(zip(xs, fits)):
            if j != default_idx:
                ax.plot(x, f, 'o', color='#D62728', markersize=7,
                        markerfacecolor='white', markeredgewidth=1.8, zorder=3)

        # Default point (filled, larger)
        ax.plot(default_idx, fits[default_idx], 'o', color='#D62728',
                markersize=9, markerfacecolor='#D62728', markeredgecolor='white',
                markeredgewidth=1.2, zorder=4)

        # Vertical dashed line at default
        ax.axvline(x=default_idx, color='gray', linestyle='--', linewidth=0.8, alpha=0.5, zorder=1)
        ax.annotate('default', xy=(default_idx, fits[default_idx]),
                    xytext=(default_idx + 0.35, y_hi - (y_hi - y_lo) * 0.08),
                    fontsize=7, color='gray', ha='left', va='top',
                    arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))

        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([str(v) for v in vals], fontsize=8.5)
        ax.set_xlabel(info['label'], fontsize=9.5)

        # Range annotation at bottom
        fit_range = fit_max - fit_min
        ax.text(0.5, 0.04, f'$\\Delta$ = {fit_range:.4f}',
                transform=ax.transAxes, ha='center', va='bottom', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFF3E0',
                          edgecolor='#D62728', alpha=0.8, linewidth=0.6))

        ax.grid(True, axis='y', alpha=0.25, linewidth=0.5)
        ax.tick_params(axis='y', labelsize=8)

        # Subplot label
        ax.text(0.03, 0.95, subplot_labels[i], transform=ax.transAxes,
                fontsize=10, fontweight='bold', va='top')

    axes[0].set_ylabel('Average Fitness', fontsize=10)

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'fig3_sensitivity.png', dpi=300)
    plt.savefig(OUT_DIR / 'fig3_sensitivity.pdf')
    plt.close()
    print("  -> Saved fig3_sensitivity.png/pdf")


# ============================================================
# Fig. 4: Visual Segmentation Comparison
# ============================================================
def generate_fig4():
    """
    Clean false-color segmentation comparison.
    1 row: Brick K=5, 5 cols (Original + 4 algorithms).
    Each segment mapped to a distinct color via tab10 colormap.
    """
    print("Generating Fig. 4: Visual comparison (false-color)...")

    sys.path.insert(0, str(BASE_DIR))
    from plan_b.experiment import _load_test_images, ALGO_MAP, _run_single
    from plan_b.fitness import compute_histogram, compute_2d_histogram

    images = _load_test_images()

    selected = [
        ('Brick', 15),
        ('Cameraman', 15),
    ]
    show_algos = ['E-MSSAO', 'RIME', 'PSO', 'GWO']
    algo_title_color = {
        'E-MSSAO': '#D62728', 'RIME': '#1F77B4',
        'PSO': '#2CA02C', 'GWO': '#9467BD',
    }

    def make_label_map(img, thresholds):
        t = np.sort(np.round(thresholds).astype(int))
        t = np.clip(t, 0, 255)
        bounds = np.concatenate(([0], t, [256]))
        labels = np.zeros(img.shape, dtype=int)
        for i in range(len(bounds) - 1):
            labels[(img >= bounds[i]) & (img < bounds[i + 1])] = i
        return labels

    def make_false_color(label_map, n_labels):
        cmap = plt.cm.get_cmap('tab20', n_labels)
        h, w = label_map.shape
        rgb = np.zeros((h, w, 3))
        for i in range(n_labels):
            rgb[label_map == i] = cmap(i)[:3]
        return rgb

    fig, axes = plt.subplots(2, 5, figsize=(9.5, 5.0))

    for row, (img_name, K) in enumerate(selected):
        print(f"  Processing {img_name} K={K}...")
        image = images[img_name]
        histogram_1d = compute_histogram(image)
        hist_2d = compute_2d_histogram(image)
        n_labels = K + 1

        axes[row, 0].imshow(image, cmap='gray', vmin=0, vmax=255)
        axes[row, 0].set_title(f'{img_name}\n(Original, $K={K}$)',
                               fontsize=8.5, fontweight='bold')
        axes[row, 0].axis('off')

        for col, algo_name in enumerate(show_algos):
            print(f"    {algo_name}...", end=" ", flush=True)
            algo_class = ALGO_MAP[algo_name]
            best_fit, best_pos = float('inf'), None
            for seed in [42, 43, 44]:
                pos, fit, _ = _run_single(
                    algo_name, algo_class, hist_2d, K,
                    pop_size=30, max_iter=500, seed=seed,
                    entropy_mode='2d', histogram_1d=histogram_1d,
                )
                if fit < best_fit:
                    best_fit, best_pos = fit, pos
            print(f"fit={best_fit:.2f}")

            labels = make_label_map(image, best_pos)
            colored = make_false_color(labels, n_labels)
            axes[row, col + 1].imshow(colored)

            is_ours = (algo_name == 'E-MSSAO')
            axes[row, col + 1].set_title(
                f'{algo_name}\n$f = {best_fit:.2f}$',
                fontsize=8,
                fontweight='bold' if is_ours else 'normal',
                color=algo_title_color[algo_name],
            )
            axes[row, col + 1].axis('off')

    plt.tight_layout(pad=0.5, h_pad=2.0)
    plt.savefig(OUT_DIR / 'fig4_visual_comparison.png', dpi=300,
                bbox_inches='tight')
    plt.savefig(OUT_DIR / 'fig4_visual_comparison.pdf', bbox_inches='tight')
    plt.close()
    print("  -> Saved fig4_visual_comparison.png/pdf")


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("Generating paper figures...")
    print("=" * 60)

    # generate_fig1()
    # generate_fig2()
    # generate_fig3()
    generate_fig4()

    print()
    print("=" * 60)
    print("All figures saved to:", OUT_DIR)
    print("=" * 60)
