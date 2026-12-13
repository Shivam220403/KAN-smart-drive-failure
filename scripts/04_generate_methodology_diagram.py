"""
Generates Fig. 1 (Proposed Methodology Block Diagram) for the IEEE Dissertation Report:
  results/figures/fig0_proposed_methodology.png
Styled cleanly after Fig. 2 of TEMSMET_330.pdf.
"""
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

FIG_PATH = Path("/home/shivam/Desktop/7th sem/UG-1 Dissertation/results/figures/fig0_proposed_methodology.png")


def draw_box(ax, x, y, w, h, title, body, facecolor="#f4f6f9", edgecolor="#2c3e50", title_bg="#2c3e50"):
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.4, edgecolor=edgecolor, facecolor=facecolor, zorder=2
    )
    ax.add_patch(rect)
    header_h = min(0.055, h * 0.34)
    header = patches.FancyBboxPatch(
        (x, y + h - header_h), w, header_h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=0, facecolor=title_bg, zorder=3
    )
    ax.add_patch(header)
    ax.text(
        x + w / 2, y + h - header_h / 2, title,
        ha="center", va="center", color="white", fontsize=9.0, fontweight="bold", zorder=4
    )
    ax.text(
        x + w / 2, y + (h - header_h) / 2, body,
        ha="center", va="center", color="#1a1a1a", fontsize=7.8, linespacing=1.3, zorder=4
    )


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.008,head_length=0.012", lw=1.4, color="#34495e"),
        zorder=5
    )


def main():
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top row: Data -> Sensors -> Feature Eng -> KAN-Safe Preprocessing
    draw_box(
        ax, 0.02, 0.58, 0.20, 0.34,
        "1. Backblaze Q1 2024",
        "25.19M Drive-Days\n291,331 Unique Drives\n978 Failed + 9,780 Healthy\n(10,758-Drive Cohort)",
        facecolor="#eef4fb", edgecolor="#1f4e79", title_bg="#1f4e79"
    )
    draw_box(
        ax, 0.26, 0.58, 0.22, 0.34,
        "2. Universal S.M.A.R.T.",
        "14 Sensors (>=96.8% Cov.)\nSMART 1, 3, 4, 5, 7, 9, 10,\n12, 192, 193, 194, 197,\n198, 199 (Raw Counters)",
        facecolor="#eef4fb", edgecolor="#1f4e79", title_bg="#1f4e79"
    )
    draw_box(
        ax, 0.52, 0.58, 0.21, 0.34,
        "3. Daemon Velocity",
        "7-Day Rolling Deltas\n(SMART 1, 5, 7, 197, 198)\n+ 7-Day Mean Temp\n(20 Total Features)",
        facecolor="#eef4fb", edgecolor="#1f4e79", title_bg="#1f4e79"
    )
    draw_box(
        ax, 0.77, 0.58, 0.21, 0.34,
        "4. KAN-Safe Pipeline",
        "14d Window (15-30d Drop)\nTrain-Only Median Impute\nsigned_log1p Compression\nZ-Score + [-3.5, 3.5] Clip",
        facecolor="#fdf3e7", edgecolor="#b45309", title_bg="#b45309"
    )

    arrow(ax, 0.235, 0.75, 0.245, 0.75)
    arrow(ax, 0.495, 0.75, 0.505, 0.75)
    arrow(ax, 0.745, 0.75, 0.755, 0.75)

    # Bottom row: Split -> Baselines & Proposed KANs -> Evaluation
    draw_box(
        ax, 0.77, 0.08, 0.21, 0.34,
        "5. Leak-Free Split",
        "Stratified by serial_number\n70% Train (7,530 Drives)\n15% Val (1,614 Drives)\n15% Test (0% Overlap)",
        facecolor="#fdf3e7", edgecolor="#b45309", title_bg="#b45309"
    )
    draw_box(
        ax, 0.49, 0.08, 0.24, 0.34,
        "6a. Baselines",
        "Linux smartd Static Rule\nCost-Sensitive LogReg\nRandom Forest & XGBoost\nMatched & Large MLPs",
        facecolor="#f3f4f6", edgecolor="#4b5563", title_bg="#4b5563"
    )
    draw_box(
        ax, 0.23, 0.08, 0.23, 0.34,
        "6b. Proposed KANs",
        "BSplineKAN (3,392 params)\nChebyKAN (2,384 params)\nFastKAN (3,056 params)\nFocal & Weighted Loss",
        facecolor="#fef2f2", edgecolor="#991b1b", title_bg="#991b1b"
    )
    draw_box(
        ax, 0.02, 0.08, 0.18, 0.34,
        "7. Evaluation",
        "PR-AUC, ROC-AUC\nDrive FDR @ FAR<=1%\nLead Time (Days)\nSize (KB), Lat (us)\n1D Sensor Curves",
        facecolor="#ecfdf5", edgecolor="#065f46", title_bg="#065f46"
    )

    arrow(ax, 0.875, 0.565, 0.875, 0.435)
    arrow(ax, 0.755, 0.25, 0.745, 0.25)
    arrow(ax, 0.475, 0.25, 0.475, 0.25)
    arrow(ax, 0.215, 0.25, 0.215, 0.25)

    plt.tight_layout()
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", FIG_PATH)


if __name__ == "__main__":
    main()
