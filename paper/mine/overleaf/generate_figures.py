"""Generate publication-quality figures for E-MSSAO paper."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman']
rcParams['mathtext.fontset'] = 'stix'
rcParams['font.size'] = 9
rcParams['axes.labelsize'] = 10
rcParams['legend.fontsize'] = 7.5
rcParams['xtick.labelsize'] = 8
rcParams['ytick.labelsize'] = 8

PAPER_DIR = Path(__file__).resolve().parent
DATA_DIR = PAPER_DIR.parents[2] / 'experiments' / 'results'
FIG_DIR = PAPER_DIR / 'figures'

ALGOS = ['PSO','GWO','WOA','SSA','HHO','EO','RIME','SAO','MS-SAO','E-MSSAO']
ALGO_COLORS = {
    'PSO':'#1f77b4','GWO':'#ff7f0e','WOA':'#2ca02c','SSA':'#d62728',
    'HHO':'#9467bd','EO':'#8c564b','RIME':'#e377c2','SAO':'#7f7f7f',
    'MS-SAO':'#bcbd22','E-MSSAO':'#17becf'
}
ALGO_MARKERS = {
    'PSO':'o','GWO':'s','WOA':'^','SSA':'v','HHO':'D',
    'EO':'p','RIME':'*','SAO':'h','MS-SAO':'P','E-MSSAO':'X'
}


def generate_cd_diagram():
    """Fig 1: Critical Difference diagram."""
    with open(f'{DATA_DIR}/segmentation_friedman.json') as f:
        friedman = json.load(f)
    ranks = friedman['avg_ranks']
    nemenyi = pd.read_csv(f'{DATA_DIR}/segmentation_nemenyi.csv')
    cd = nemenyi['CD'].iloc[0]

    sorted_algos = sorted(ranks.keys(), key=lambda x: ranks[x])
    n = len(sorted_algos)

    # Build groups of connected (non-significant) algorithms
    groups = []
    for i in range(n):
        for j in range(i+1, n):
            a, b = sorted_algos[i], sorted_algos[j]
            if abs(ranks[a] - ranks[b]) < cd:
                merged = False
                for g in groups:
                    if a in g or b in g:
                        g.add(a); g.add(b)
                        merged = True; break
                if not merged:
                    groups.append({a, b})
    # Merge overlapping groups
    merged_groups = []
    for g in groups:
        found = False
        for mg in merged_groups:
            if mg & g:
                mg |= g; found = True; break
        if not found:
            merged_groups.append(g)

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(-0.5, 2.2)
    ax.invert_yaxis()

    # Top axis for ranks
    half = n // 2
    left_algos = sorted_algos[:half]
    right_algos = sorted_algos[half:]

    y_line = 0.0
    ax.plot([1, n], [y_line, y_line], 'k-', lw=1.2)
    for i in range(1, n+1):
        ax.plot([i, i], [y_line - 0.05, y_line + 0.05], 'k-', lw=1)
        ax.text(i, y_line - 0.12, str(i), ha='center', va='bottom', fontsize=8)

    # Place algorithms
    y_offset_left = 0.35
    y_offset_right = 0.35
    spacing = 0.22

    for idx, algo in enumerate(left_algos):
        r = ranks[algo]
        y_end = y_offset_left + idx * spacing
        ax.plot([r, r], [y_line, y_end], 'k-', lw=0.8)
        ax.plot([r, 0.6], [y_end, y_end], 'k-', lw=0.8)
        weight = 'bold' if algo in ['E-MSSAO', 'RIME'] else 'normal'
        ax.text(0.55, y_end, f'{algo} ({r:.2f})', ha='right', va='center', fontsize=8, fontweight=weight)

    for idx, algo in enumerate(right_algos):
        r = ranks[algo]
        y_end = y_offset_right + idx * spacing
        ax.plot([r, r], [y_line, y_end], 'k-', lw=0.8)
        ax.plot([r, n + 0.4], [y_end, y_end], 'k-', lw=0.8)
        weight = 'bold' if algo in ['E-MSSAO', 'RIME'] else 'normal'
        ax.text(n + 0.45, y_end, f'{algo} ({r:.2f})', ha='left', va='center', fontsize=8, fontweight=weight)

    # Draw CD bar
    cd_y = -0.35
    mid = (n + 1) / 2
    ax.annotate('', xy=(mid - cd/2, cd_y), xytext=(mid + cd/2, cd_y),
                arrowprops=dict(arrowstyle='<->', lw=1.5, color='red'))
    ax.text(mid, cd_y - 0.12, f'CD = {cd:.3f}', ha='center', va='bottom', fontsize=8, color='red')

    # Draw group bars
    bar_y_start = -0.08
    for gi, group in enumerate(merged_groups):
        r_vals = [ranks[a] for a in group]
        r_min, r_max = min(r_vals), max(r_vals)
        bar_y = bar_y_start - gi * 0.08
        ax.plot([r_min, r_max], [bar_y, bar_y], 'k-', lw=3, solid_capstyle='round')

    ax.axis('off')
    fig.tight_layout()
    fig.savefig(f'{FIG_DIR}/fig1_cd_diagram.pdf', bbox_inches='tight', dpi=300)
    print('Fig 1 saved.')


def generate_convergence():
    """Fig 2: Convergence curves for K=15 and K=25."""
    with open(f'{DATA_DIR}/segmentation_convergence.json') as f:
        conv = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8))
    image = 'Cameraman'

    for ax_idx, K in enumerate([15, 25]):
        ax = axes[ax_idx]
        for algo in ALGOS:
            key = f'{image}_K{K}_{algo}'
            if key in conv:
                data = conv[key]
                iters = np.arange(len(data))
                lw = 1.8 if algo in ['E-MSSAO', 'RIME'] else 0.9
                alpha = 1.0 if algo in ['E-MSSAO', 'RIME', 'PSO'] else 0.6
                ax.plot(iters, data, label=algo, color=ALGO_COLORS[algo],
                       lw=lw, alpha=alpha)

        ax.set_xlabel('Iteration')
        ax.set_ylabel('Fitness')
        ax.set_title(f'{image}, $K = {K}$', fontsize=10)
        ax.grid(True, alpha=0.3, linewidth=0.5)

    axes[1].legend(loc='upper right', ncol=2, framealpha=0.9, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(f'{FIG_DIR}/fig2_convergence.pdf', bbox_inches='tight', dpi=300)
    print('Fig 2 saved.')


def generate_sensitivity():
    """Fig 3: Parameter sensitivity analysis."""
    df = pd.read_csv(f'{DATA_DIR}/sensitivity_results.csv')

    params = [
        ('sigma', [1.0, 3.0, 5.0, 7.0, 10.0], r'$\sigma$'),
        ('perturbation_init', [0.5, 1.0, 3.0, 5.0, 10.0], r'$\sigma_{\mathrm{init}}$'),
        ('perturbation_escape', [0.5, 1.0, 2.0, 4.0, 8.0], r'$\sigma_{\mathrm{esc}}$'),
    ]
    defaults = {'sigma': 5.0, 'perturbation_init': 3.0, 'perturbation_escape': 2.0}

    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.5))

    for ax_idx, (param_name, values, label) in enumerate(params):
        ax = axes[ax_idx]
        sub = df[df['Parameter'] == param_name]
        means = []
        for v in values:
            rows = sub[sub['Value'] == v]
            means.append(rows['Mean_Fitness'].mean())

        ax.plot(range(len(values)), means, 'ko-', markersize=5, lw=1.5)
        default_idx = values.index(defaults[param_name])
        ax.plot(default_idx, means[default_idx], 'r*', markersize=12, zorder=5)
        ax.axhline(y=means[default_idx], color='r', ls='--', lw=0.8, alpha=0.5)

        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([str(v) for v in values])
        ax.set_xlabel(label)
        if ax_idx == 0:
            ax.set_ylabel('Average Fitness')
        ax.grid(True, alpha=0.3, linewidth=0.5)

        y_range = max(means) - min(means)
        if y_range < 0.001:
            mid = np.mean(means)
            ax.set_ylim(mid - 0.05, mid + 0.05)

    fig.tight_layout()
    fig.savefig(f'{FIG_DIR}/fig3_sensitivity.pdf', bbox_inches='tight', dpi=300)
    print('Fig 3 saved.')


if __name__ == '__main__':
    generate_cd_diagram()
    generate_convergence()
    generate_sensitivity()
    print('All figures generated.')
