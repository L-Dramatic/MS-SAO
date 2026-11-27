import sys
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Handle fonts gracefully
matplotlib.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

fig, ax = plt.subplots(figsize=(11, 15))
ax.set_xlim(0, 100)
ax.set_ylim(-3, 150)
ax.axis('off')

# Colors
C_INPUT_FILL = '#e3f2fd'
C_INPUT_EDGE = '#1976d2'
C_OUR_FILL   = '#fff3e0'
C_OUR_EDGE   = '#f57c00'
C_SAO_FILL   = '#f5f5f5'
C_SAO_EDGE   = '#757575'
C_METRIC_FILL= '#e8f5e9'
C_METRIC_EDGE= '#388e3c'

def draw_group(x, y, w, h, title):
    ax.add_patch(patches.Rectangle((x, y), w, h, facecolor='#fafafa', edgecolor='#b0bec5', linestyle='--', linewidth=2, zorder=0))
    ax.text(x + 2, y + h - 1.5, title, ha='left', va='top', fontsize=12, fontweight='bold', color='#607d8b', zorder=1)

def draw_box(x, y, w, h, text, facecolor, edgecolor):
    b_x, b_y = x - w/2, y - h/2
    box = patches.FancyBboxPatch((b_x, b_y), w, h, boxstyle="round,pad=0.5,rounding_size=2",
                                 linewidth=2, edgecolor=edgecolor, facecolor=facecolor, zorder=2)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=11, fontweight='bold', color='#212121', zorder=3, multialignment='center')

def draw_arrow(x1, y1, x2, y2, text=None, text_offset=(0,0)):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), xycoords='data', textcoords='data',
                arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.7", facecolor="black", edgecolor="black", lw=2), zorder=1)
    if text:
        ax.text((x1+x2)/2 + text_offset[0], (y1+y2)/2 + text_offset[1], text, ha='center', va='center', fontsize=10, fontweight='bold', backgroundcolor='#fafafa', zorder=2)

def draw_line(x1, y1, x2, y2):
    ax.plot([x1, x2], [y1, y2], color="black", lw=2, zorder=1)

# Title
ax.text(50, 146, "E-MSSAO System Architecture", ha='center', va='center', fontsize=19, fontweight='bold', color='#263238')
# Outline key
key_y = 143
draw_box(18, key_y, 4, 1.5, "", C_OUR_FILL, C_OUR_EDGE); ax.text(22, key_y, " Proposed Strategies", ha='left', va='center', fontsize=10)
draw_box(43, key_y, 4, 1.5, "", C_SAO_FILL, C_SAO_EDGE); ax.text(47, key_y, " SAO Framework", ha='left', va='center', fontsize=10)
draw_box(68, key_y, 4, 1.5, "", C_METRIC_FILL, C_METRIC_EDGE); ax.text(72, key_y, " Fitness & Features", ha='left', va='center', fontsize=10)

# Groups
draw_group(5, 107, 90, 26, "1. Feature Extraction & Pre-processing")
draw_group(5, 84, 90, 21, "2. Histogram-Guided Mixed Initialization")
draw_group(5, 5, 90, 76, "3. E-MSSAO Main Optimization Loop")

# Input
draw_box(50, 138, 30, 5, "Input Original Grayscale Image", C_INPUT_FILL, C_INPUT_EDGE)
draw_arrow(50, 135.5, 50, 128)
draw_line(50, 131, 80, 131); draw_arrow(80, 131, 80, 128)

# Preprocessing
draw_box(50, 125, 45, 5, "Compute 1D Histogram & Gaussian Smoothing", C_METRIC_FILL, C_METRIC_EDGE)
draw_box(80, 118, 20, 9, "Compute 2D\nJoint Histogram", C_METRIC_FILL, C_METRIC_EDGE)
draw_arrow(50, 122.5, 50, 117)
draw_box(50, 114, 45, 5, "Extract Valleys & Peaks -> Candidate Set C", C_OUR_FILL, C_OUR_EDGE)

# Init
draw_arrow(50, 111.5, 20, 102)
draw_box(20, 98, 22, 7, "Sample N from C\n(Hist-Guided)", C_OUR_FILL, C_OUR_EDGE)
draw_box(50, 98, 20, 7, "Generate N\n(Tent Map)", C_SAO_FILL, C_SAO_EDGE)
draw_box(80, 98, 20, 7, "Generate N\n(QOBL)", C_SAO_FILL, C_SAO_EDGE)
draw_line(20, 94.5, 20, 91.5); draw_line(20, 91.5, 50, 91.5)
draw_line(80, 94.5, 80, 91.5); draw_line(80, 91.5, 50, 91.5)
draw_arrow(50, 94.5, 50, 89)

draw_box(50, 88, 48, 5, "Merge 3N Pool & Select Best N Solutions", C_SAO_FILL, C_SAO_EDGE)

# Loop Start
draw_arrow(50, 85.5, 50, 80)
draw_box(50, 77, 43, 5, "Sorted Threshold Repair ( t1 < t2 ... )", C_OUR_FILL, C_OUR_EDGE)
draw_arrow(50, 74.5, 50, 70)
draw_box(50, 67, 43, 5, "Partition: Exploration (N1) & Exploitation (N2)", C_SAO_FILL, C_SAO_EDGE)

draw_line(50, 64.5, 30, 64.5); draw_arrow(30, 64.5, 30, 61)
draw_line(50, 64.5, 75, 64.5); draw_arrow(75, 64.5, 75, 54)

# Exploration left
draw_box(30, 58, 35, 5, "Stagnation Check (Stagnant > tau?)", C_SAO_FILL, C_SAO_EDGE)
draw_line(30, 55.5, 16, 55.5); draw_arrow(16, 55.5, 16, 48, text="  Yes  ")
draw_line(30, 55.5, 44, 55.5); draw_arrow(44, 55.5, 44, 48, text="  No  ")
draw_box(16, 44, 22, 7, "Valley-Jump Escape\n/ Lévy / DE", C_OUR_FILL, C_OUR_EDGE)
draw_box(44, 44, 22, 7, "Brownian Motion\nPerturbation", C_SAO_FILL, C_SAO_EDGE)

# Exploitation right
draw_box(75, 50, 24, 7, "Temperature-Decay\nConvergence", C_SAO_FILL, C_SAO_EDGE)

# Return
draw_line(16, 40.5, 16, 37.5); draw_line(16, 37.5, 50, 37.5)
draw_line(44, 40.5, 44, 37.5); draw_line(44, 37.5, 50, 37.5)
draw_line(75, 46.5, 75, 37.5); draw_line(75, 37.5, 50, 37.5)
draw_arrow(50, 37.5, 50, 35)

draw_box(50, 32, 40, 5, "Sorted Threshold Repair", C_OUR_FILL, C_OUR_EDGE)

# Eval
draw_arrow(50, 29.5, 50, 27)
draw_line(80, 113.5, 96, 113.5); draw_line(96, 113.5, 96, 24)
draw_arrow(96, 24, 65, 24, text=" 2D Matrix")
draw_box(50, 24, 30, 5, "Fitness Eval (2D Kapur)", C_METRIC_FILL, C_METRIC_EDGE)

# Refine & Output
draw_arrow(50, 21.5, 50, 19)
draw_box(50, 16, 43, 5, "Greedy Local Refinement on Global Best", C_OUR_FILL, C_OUR_EDGE)

draw_arrow(50, 13.5, 50, 11)
draw_box(50, 8, 26, 5, "Max Iterations Reached?", C_SAO_FILL, C_SAO_EDGE)

draw_line(37, 8, 2, 8); draw_line(2, 8, 2, 77); draw_arrow(2, 77, 28.5, 77, text="   No   ")

draw_arrow(63, 8, 77, 8, text="  Yes  ")
draw_box(86, 8, 17, 5, "Output t*\n(Segmented)", C_INPUT_FILL, C_INPUT_EDGE)

plt.savefig(Path(__file__).with_name('EMSSAO_Architecture.pdf'), format='pdf', bbox_inches='tight', dpi=300)
plt.savefig(Path(__file__).with_name('EMSSAO_Architecture.png'), format='png', bbox_inches='tight', dpi=300)
print('Generation Success')
