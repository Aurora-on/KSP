"""Generate crisp vector ICML Figure 1 (Architecture Overview) with zero internal jargon."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = Path(__file__).resolve().parents[1] / "figures"
mpl.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})


def box(ax, x, y, w, h, *, fc="white", ec="#2D3748", lw=1.2, r=0.14, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, *, color="#2D3748", lw=1.35, rad=0.0, ls="-", z=4):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>,head_length=5.5,head_width=3.2",
                        color=color, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(a)
    return a


def stage_panel(ax, x, y, w, h, title, fc, hc):
    box(ax, x, y, w, h, fc=fc, ec=hc, lw=1.4, r=0.18, z=1)
    box(ax, x, y + h - 0.56, w, 0.56, fc=hc, ec=hc, lw=1.0, r=0.14, z=2)
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="white", zorder=3)


def main():
    fig, ax = plt.subplots(figsize=(15.4, 6.2))
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    pill = dict(facecolor="white", edgecolor="none", pad=1.6, alpha=0.95)

    # Main 4 stage panels with generous inter-panel gaps (0.60 units)
    Y0, H = 1.10, 4.85
    stage_panel(ax, 0.12, Y0, 2.86, H, "1. Source Pretraining", "#EEF5FC", "#1E5A96")
    stage_panel(ax, 3.58, Y0, 3.06, H, "2. Few-Shot Adaptation", "#ECF7F2", "#147A59")
    stage_panel(ax, 7.28, Y0, 4.66, H, "3. Contact-Safe Imagination", "#FEF7EA", "#B86B00")
    stage_panel(ax, 12.56, Y0, 2.72, H, "4. Live KSP Control", "#F3F0FC", "#5B3E96")

    # --- Panel 1 ---
    box(ax, 0.32, 4.28, 2.46, 0.90, ec="#1E5A96")
    ax.text(1.55, 4.86, "6-DOF Lunar Simulator", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1A202C", zorder=3)
    ax.text(1.55, 4.53, "10 Hz · 4,859 kg · 60 kN\nRight-Handed ENU Frame", ha="center", va="center", fontsize=7.6, color="#4A5568", zorder=3)

    box(ax, 0.32, 2.82, 2.46, 1.02, ec="#1E5A96")
    ax.text(1.55, 3.51, "Body-Frame World Model", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1A202C", zorder=3)
    ax.text(1.55, 3.10, "Body-frame Δv, Δω\nSO(3) Exp-Map Attitude", ha="center", va="center", fontsize=7.6, color="#4A5568", zorder=3)

    box(ax, 0.32, 1.38, 2.46, 0.96, ec="#1E5A96")
    ax.text(1.55, 2.02, "Pretrained Base Policy", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1A202C", zorder=3)
    ax.text(1.55, 1.65, "SO(2) Yaw-Invariant MLP\n(100% Safety Prior)", ha="center", va="center", fontsize=7.6, color="#4A5568", zorder=3)

    arrow(ax, 1.55, 4.28, 1.55, 3.86, color="#1E5A96")
    arrow(ax, 1.55, 2.82, 1.55, 2.36, color="#1E5A96")

    # --- Panel 2 ---
    box(ax, 3.80, 4.48, 2.62, 0.68, fc="#D55E00", ec="#A84300", lw=1.2, r=0.28)
    ax.text(5.11, 4.82, "12 Real KSP Flights\n(3,818 transitions)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="white", zorder=3)

    box(ax, 3.76, 2.82, 2.70, 1.02, ec="#147A59")
    ax.text(5.11, 3.51, "Causal Actuator Residual", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1A202C", zorder=3)
    ax.text(5.11, 3.10, "2-Step FIR Command Delay\nNonlinear Onset & Body Bias", ha="center", va="center", fontsize=7.6, color="#4A5568", zorder=3)

    box(ax, 3.76, 1.34, 2.70, 1.06, ec="#147A59", lw=1.5)
    ax.text(5.11, 2.08, "Continuous Residual DR", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#147A59", zorder=3)
    ax.text(5.11, 1.65, "Residual α ∈ [-0.2, 1.3]\n4-Axis: Grav, Thrust, Mass, Inertia", ha="center", va="center", fontsize=7.4, color="#4A5568", zorder=3)

    arrow(ax, 2.80, 3.33, 3.74, 3.33, color="#147A59")
    ax.text(3.28, 3.52, "Freeze", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#147A59", bbox=pill, zorder=6)
    arrow(ax, 5.11, 4.46, 5.11, 3.86, color="#A84300")
    arrow(ax, 5.11, 2.82, 5.11, 2.42, color="#147A59")

    # --- Panel 3 ---
    box(ax, 7.48, 4.08, 4.26, 1.12, fc="#F0FBF6", ec="#009E73", lw=1.5)
    ax.text(9.61, 4.96, "Smooth Contact-Safe Objective", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#0B6E50", zorder=3)
    ax.text(7.62, 4.55, "• Detach contact-feature gradients (zero forward drift)", ha="left", va="center", fontsize=7.6, color="#1A202C", zorder=3)
    ax.text(7.62, 4.26, "• Sub-step impact interpolation + <10 m braking bound", ha="left", va="center", fontsize=7.6, color="#1A202C", zorder=3)

    # Focal Causal EMA Policy container
    box(ax, 7.48, 1.34, 4.26, 2.34, fc="white", ec="#24292F", lw=1.8, r=0.14)
    ax.text(9.61, 3.45, "Causal EMA Memory Policy", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1A202C", zorder=3)

    # Input label inside Panel 3
    ax.text(7.80, 2.36, "$s_t$\n(14D +\ncontact)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#2D3748", zorder=3)

    # Upper branch: 16D Body-Frame Response Encoder -> Causal EMA
    box(ax, 8.26, 2.58, 1.38, 0.58, fc="#EEF5FC", ec="#0072B2", lw=1.1, r=0.08)
    ax.text(8.95, 2.95, "Body Response Enc.", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#0072B2", zorder=3)
    ax.text(8.95, 2.70, "$\\xi_t \\in \\mathbb{R}^{16}$", ha="center", va="center", fontsize=7.2, color="#4A5568", zorder=3)

    box(ax, 9.88, 2.58, 0.94, 0.58, fc="#ECF7F2", ec="#009E73", lw=1.1, r=0.08)
    ax.text(10.35, 2.95, "Causal EMA", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#009E73", zorder=3)
    ax.text(10.35, 2.70, "$\\beta = 0.7$", ha="center", va="center", fontsize=7.3, color="#1A202C", zorder=3)

    # Additive hidden-layer injection node (+) feeding into Yaw-Invariant MLP
    plus = Circle((8.92, 1.88), 0.13, facecolor="#EDF2F7", edgecolor="#24292F", linewidth=1.2, zorder=4)
    ax.add_patch(plus)
    ax.text(8.92, 1.88, "+", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#24292F", zorder=5)

    # Lower branch: Yaw-Invariant MLP (hidden-layer fusion -> action)
    box(ax, 9.26, 1.59, 1.66, 0.58, fc="#FEF7EA", ec="#B86B00", lw=1.1, r=0.08)
    ax.text(10.09, 1.96, "Yaw-Invariant MLP", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#B86B00", zorder=3)
    ax.text(10.09, 1.71, "width = 128 · tanh", ha="center", va="center", fontsize=6.9, color="#4A5568", zorder=3)

    ax.text(11.42, 1.88, "$u_t$\n(4D)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1A202C", zorder=3)

    # Internal arrows in Panel 3 (exact match to HistoryActor: hidden-layer injection)
    arrow(ax, 8.06, 2.54, 8.25, 2.86, lw=1.1)
    arrow(ax, 9.65, 2.87, 9.87, 2.87, lw=1.1)
    arrow(ax, 10.35, 2.57, 9.03, 1.98, lw=1.1, color="#009E73", rad=-0.12)
    ax.text(9.72, 2.34, "$W_m h_t$", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#009E73", bbox=dict(facecolor="white", edgecolor="none", pad=0.8), zorder=6)
    arrow(ax, 8.06, 2.15, 8.79, 1.91, lw=1.1)
    arrow(ax, 9.05, 1.88, 9.25, 1.88, lw=1.1)
    arrow(ax, 10.93, 1.88, 11.24, 1.88, lw=1.1)

    # Gradient arrow from objective to policy
    arrow(ax, 9.61, 4.06, 9.61, 3.70, color="#009E73", lw=1.6)
    ax.text(9.74, 3.88, "$\\nabla_\\theta \\mathcal{L}_{\\mathrm{safe}}$", ha="left", va="center", fontsize=8.2, fontweight="bold", color="#009E73")

    # Bidirectional imagined rollout arrows between Panel 2 and Panel 3
    arrow(ax, 6.48, 2.02, 7.46, 2.02, color="#24292F", lw=1.35)
    arrow(ax, 7.46, 1.72, 6.48, 1.72, color="#24292F", lw=1.35)
    ax.text(6.96, 2.22, "Imagined\nRollouts", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#24292F", bbox=pill, zorder=6)
    ax.text(6.96, 1.54, "(0 extra\nflights)", ha="center", va="top", fontsize=6.9, color="#4A5568", bbox=pill, zorder=6)

    # --- Panel 4 ---
    box(ax, 12.74, 3.88, 2.36, 1.08, ec="#5B3E96")
    ax.text(13.92, 4.62, "Lockstep Real-Time Bridge", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1A202C", zorder=3)
    ax.text(13.92, 4.18, "Batched kRPC · 20 ms Ticks\nZero Clock Drift", ha="center", va="center", fontsize=7.4, color="#4A5568", zorder=3)

    box(ax, 12.74, 1.48, 2.36, 1.52, fc="white", ec="#5B3E96", lw=1.4)
    ax.text(13.92, 2.74, "Closed-Loop KSP 1.12.5", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#5B3E96", zorder=3)
    t_ring = Circle((13.92, 2.04), 0.38, facecolor="#F3F0FC", edgecolor="#D55E00", linestyle="--", linewidth=1.3, zorder=3)
    ax.add_patch(t_ring)
    ax.scatter([13.92], [2.04], marker="^", s=70, color="#5B3E96", zorder=4)
    ax.text(13.92, 1.60, "5 m Target · 2.0 m/s Limit", ha="center", va="center", fontsize=7.3, color="#4A5568", zorder=3)

    # Deployment arrow from Panel 3 to Panel 4 (cleanly inside gap)
    arrow(ax, 11.76, 2.68, 12.72, 4.35, color="#5B3E96", lw=1.45, rad=-0.16)
    ax.text(12.24, 3.68, "Frozen\nPolicy", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#5B3E96", bbox=pill, zorder=6)

    # Closed-loop arrows in Panel 4
    arrow(ax, 13.62, 3.86, 13.62, 3.02, color="#5B3E96", lw=1.3)
    ax.text(13.50, 3.44, "$u_t$", ha="right", va="center", fontsize=8.0, fontweight="bold", color="#5B3E96")
    arrow(ax, 14.22, 3.02, 14.22, 3.86, color="#5B3E96", lw=1.3)
    ax.text(14.33, 3.44, "$\\mathrm{obs}_t$,\n$\\mathrm{contact}_t$", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#5B3E96")

    # --- Bottom Summary Strip ---
    box(ax, 0.12, 0.14, 15.16, 0.72, fc="#F4F6F8", ec="#CBD5E1", lw=1.1, r=0.12, z=1)
    ax.plot([5.16, 5.16], [0.24, 0.76], color="#CBD5E1", lw=1.2, zorder=2)
    ax.plot([10.28, 10.28], [0.24, 0.76], color="#CBD5E1", lw=1.2, zorder=2)

    ax.text(2.64, 0.50, "Few-Shot Imagination (6–12 Flights)\n91.3% (6 fl.) · 97.9% (12 fl.) vs 9.9% Replay", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#1E5A96")
    ax.text(7.72, 0.50, "2×2 Factorial Memory × DR (123k Evals)\n99.7% vs 65.1% Static (+34.6 pp, 0 Crashes)", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#147A59")
    ax.text(12.78, 0.50, "Live KSP 1.12.5 Closed-Loop (30 Flights)\n15/15 Ours ≤ 5 m · 3/3 vs 0/3 at 6 Flights", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#5B3E96")

    for ext in ("png", "svg"):
        fig.savefig(OUT / f"icml_fig1_architecture.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Generated icml_fig1_architecture.png and .svg")


if __name__ == "__main__":
    main()
