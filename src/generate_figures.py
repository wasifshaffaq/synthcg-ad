"""
Generate Publication-Ready IEEE Journal Figures from results/benchmark_results.json.

Outputs both vector PDF and 300-DPI PNG files under figures/:
  1. fig1_architecture.(pdf|png)
  2. fig2_ecdf_validation.(pdf|png)
  3. fig3_detection_roc_pr.(pdf|png)
  4. fig4_sensitivity_robustness.(pdf|png)
  5. fig5_latency_resources.(pdf|png)
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JSON_IN = os.path.join(ROOT_DIR, "results", "benchmark_results.json")
FIG_DIR = os.path.join(ROOT_DIR, "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

MODEL_COLORS = {
    "Isolation Forest": "#6c757d",
    "L-AE (14D MSE)": "#457b9d",
    "Abl: 14D + Maha": "#2a9d8f",
    "Kitsune (KitNET)": "#1d3557",
    "Abl: Dual-Sub MSE": "#e9c46a",
    "CF-CAD (Proposed)": "#d62828",
}

SHORT_LABELS = {
    "Isolation Forest": "iForest",
    "L-AE (14D MSE)": "L-AE (14D)",
    "Abl: 14D + Maha": "14D + Maha",
    "Kitsune (KitNET)": "Kitsune",
    "Abl: Dual-Sub MSE": "Dual MSE",
    "CF-CAD (Proposed)": "CF-CAD",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 4.2), dpi=300)
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, title, body, title_col="#111111", body_col="#222222"):
        sh = FancyBboxPatch(
            (x + 0.06, y - 0.06), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="#00000018", edgecolor="none", zorder=1
        )
        ax.add_patch(sh)
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=2
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=title_col, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=7.2, color=body_col, zorder=3, linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3.2",
            color="#222222", linewidth=1.2, zorder=4
        )
        ax.add_patch(arr)

    # Stage 1: Encrypted Stream
    box(0.2, 1.75, 2.55, 1.7, "#edf2f4", "#457b9d",
        "Encrypted GFN Stream",
        "IP/TCP/UDP Headers Only\nPorts 322, 49003–49006\nZero Payload Buffering")

    # Stage 2: O(1) Extractor
    arrow(2.80, 2.6, 3.25, 2.6)
    box(3.3, 1.55, 2.85, 2.1, "#fff3cd", "#d4a017",
        "O(1) Streaming Extractor",
        "$\\Delta W = 100$ ms Windows\n$B=10$ Bins (80 B/session)\nRunning IAT & 10-bin XCorr")

    # Fork to Dual Subspaces
    arrow(6.20, 3.05, 6.80, 3.75)
    arrow(6.20, 2.15, 6.80, 1.45)

    # Top branch: Volumetric
    box(6.85, 3.05, 3.15, 1.45, "#e0fbfc", "#1d3557",
        "Volumetric AE (8-4-8)",
        "$\\mathbf{x}_{\\mathrm{vol}} \\in \\mathbb{R}^8$ ($f_1$–$f_8$)\ntanh Bottleneck (76 params)\nIsotropic MSE $e_{\\mathrm{vol}}$")

    # Bottom branch: Coupling
    box(6.85, 0.70, 3.15, 1.55, "#fde2e4", "#c1121f",
        "Coupling AE (6-3-6) + Maha",
        "$\\mathbf{x}_{\\mathrm{cpl}} \\in \\mathbb{R}^6$ ($f_9$–$f_{14}$)\ntanh Bottleneck (45 params)\n$\\mathbf{r}_{\\mathrm{cpl}}^\\top(\\Sigma_{\\mathrm{cpl}}+\\lambda\\mathbf{I}_6)^{-1}\\mathbf{r}_{\\mathrm{cpl}}$")

    # Merge into Fusion
    arrow(10.05, 3.77, 10.60, 2.95)
    arrow(10.05, 1.47, 10.60, 2.25)

    box(10.65, 1.65, 2.65, 1.9, "#e8f5e9", "#2e7d32",
        "Z-Score & Peak Fusion",
        "$z_{\\mathrm{vol}}, z_{\\mathrm{cpl}}$ Standardized\n$\\beta_{\\mathrm{cpl}}=0.55, \\gamma=0.35$\n$\\max(z_{\\mathrm{vol}}, z_{\\mathrm{cpl}})$ Guard")

    arrow(13.35, 2.6, 13.75, 2.6)
    box(13.8, 1.70, 1.6, 1.8, "#1d3557", "#0b132b",
        "Edge Alert",
        "Window $\\tau_{0.962}$\n$\\mathrm{WAD}_p$ ($\\alpha=0.8$)\n< 1 ms SLA",
        title_col="#ffffff", body_col="#e0e1dd")

    ax.set_title("SynthCG-AD & CF-CAD: O(1) Per-Packet Extraction and Dual-Subspace Mahalanobis Scoring",
                 fontsize=10.2, fontweight="bold", pad=6)
    save_fig(fig, "fig1_architecture")


def make_fig2_ecdf(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), dpi=300)
    ecdfs = data["ecdf_curves"]
    ks_rows = {r["key"]: r for r in data["ks_validation"]}

    panels = [
        ("video_iat_ms", "(a) Downstream Video IAT (ms)", "Inter-Arrival Time (ms)", (0, 12)),
        ("input_iat_ms", "(b) Upstream User Input IAT (ms)", "Inter-Arrival Time (ms)", (0, 22)),
        ("video_mbps", "(c) Downstream Video Throughput (Mbps)", "Throughput (Mbps)", (0, 38)),
    ]

    for ax, (key, title, xlabel, xlim) in zip(axes, panels):
        c = ecdfs[key]
        m = ks_rows[key]
        ax.plot(c["real_x"], c["real_y"], color="#1d3557", lw=2.0, label="Real LORIA Holdout")
        ax.plot(c["synth_x"], c["synth_y"], color="#d62828", lw=1.8, linestyle="--", label="SynthCG-v1 (GMM)")
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Empirical CDF")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right")
        ax.text(
            0.96, 0.24,
            f"KS D = {m['ks_d']:.4f}\nRMSE = {m['rmse']:.3f}\nCDF R² = {m['cdf_r2_pct']:.2f}%",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.3, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )

    fig.tight_layout()
    save_fig(fig, "fig2_ecdf_validation")


def make_fig3_detection(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=300)

    # (a) Per-Attack TPR Grouped Bars
    attacks = list(data["per_attack"].keys())
    bar_models = ["Isolation Forest", "L-AE (14D MSE)", "Kitsune (KitNET)", "Abl: 14D + Maha", "CF-CAD (Proposed)"]
    x = np.arange(len(attacks))
    w = 0.16
    for i, m in enumerate(bar_models):
        vals = [data["per_attack"][a][m]["tpr"] for a in attacks]
        axes[0].bar(x + (i - 2.0) * w, vals, w, label=SHORT_LABELS[m], color=MODEL_COLORS[m])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["A1\nAmp", "A2\nSYN", "A3\nFlow", "A4\nBW", "A5\nJitt", "A6\nMix"])
    axes[0].set_ylim(0, 1.24)
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("(a) Per-Attack Detection Rate (A1–A6)", fontweight="bold")
    axes[0].legend(loc="upper center", ncol=3, fontsize=6.4, frameon=True)

    # (b) ROC Curves
    mb = data["main_benchmark"]
    for m in ["Isolation Forest", "Kitsune (KitNET)", "L-AE (14D MSE)", "Abl: Dual-Sub MSE", "Abl: 14D + Maha", "CF-CAD (Proposed)"]:
        rc = data["roc_curves"][m]
        ls = "-" if m == "CF-CAD (Proposed)" else ("--" if "Abl:" in m else "-.")
        lw = 2.1 if m == "CF-CAD (Proposed)" else 1.4
        axes[1].plot(rc["x"], rc["y"], color=MODEL_COLORS[m], linestyle=ls, lw=lw,
                     label=f"{SHORT_LABELS[m]} ({mb[m]['auroc']:.3f})")
    axes[1].plot([0, 1], [0, 1], ":", color="#999999", lw=1.0)
    axes[1].set_xlim(-0.01, 0.35)
    axes[1].set_ylim(0.50, 1.01)
    axes[1].set_xlabel("False Positive Rate (Zoomed 0–0.35)")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("(b) Window-Level ROC Curves", fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=6.9)

    # (c) Precision-Recall Curves
    for m in ["Isolation Forest", "Kitsune (KitNET)", "L-AE (14D MSE)", "Abl: Dual-Sub MSE", "Abl: 14D + Maha", "CF-CAD (Proposed)"]:
        pc = data["pr_curves"][m]
        ls = "-" if m == "CF-CAD (Proposed)" else ("--" if "Abl:" in m else "-.")
        lw = 2.1 if m == "CF-CAD (Proposed)" else 1.4
        axes[2].plot(pc["x"], pc["y"], color=MODEL_COLORS[m], linestyle=ls, lw=lw,
                     label=f"{SHORT_LABELS[m]} ({mb[m]['auprc']:.3f})")
    axes[2].set_xlim(0.0, 1.02)
    axes[2].set_ylim(0.45, 1.02)
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].set_title("(c) Window-Level Precision-Recall Curves", fontweight="bold")
    axes[2].legend(loc="lower left", fontsize=6.9)

    fig.tight_layout()
    save_fig(fig, "fig3_detection_roc_pr")


def make_fig4_robustness(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=300)
    contam = data["contamination_robustness"]
    pcts = ["0%", "5%", "10%", "20%"]
    x_pct = [0, 5, 10, 20]

    # (a) AUROC under Contamination
    for m in ["Isolation Forest", "Kitsune (KitNET)", "L-AE (14D MSE)", "Abl: Dual-Sub MSE", "Abl: 14D + Maha", "CF-CAD (Proposed)"]:
        vals = [contam[p][m]["auroc"] for p in pcts]
        lw = 2.2 if m == "CF-CAD (Proposed)" else 1.4
        mk = "D" if m == "CF-CAD (Proposed)" else "o"
        axes[0].plot(x_pct, vals, marker=mk, markersize=4.5, lw=lw, color=MODEL_COLORS[m], label=SHORT_LABELS[m])
    axes[0].set_xticks(x_pct)
    axes[0].set_ylim(0.65, 1.01)
    axes[0].set_xlabel("Training Contamination (%)")
    axes[0].set_ylabel("Threshold-Free AUROC")
    axes[0].set_title("(a) Ranking Stability Under Contamination", fontweight="bold")
    axes[0].legend(loc="lower left", fontsize=6.8)

    # (b) Thresholded F1 under Contamination
    for m in ["Isolation Forest", "Kitsune (KitNET)", "L-AE (14D MSE)", "Abl: Dual-Sub MSE", "Abl: 14D + Maha", "CF-CAD (Proposed)"]:
        vals = [contam[p][m]["f1"] for p in pcts]
        lw = 2.2 if m == "CF-CAD (Proposed)" else 1.4
        mk = "D" if m == "CF-CAD (Proposed)" else "s"
        axes[1].plot(x_pct, vals, marker=mk, markersize=4.5, lw=lw, color=MODEL_COLORS[m], label=SHORT_LABELS[m])
    axes[1].axvline(3.8, color="#666666", linestyle=":", lw=1.1, label="q_0.962 Nominal (3.8%)")
    axes[1].set_xticks(x_pct)
    axes[1].set_ylim(0.25, 1.01)
    axes[1].set_xlabel("Training Contamination (%)")
    axes[1].set_ylabel("Window F1 (Fixed q=0.962)")
    axes[1].set_title("(b) Fixed-Threshold F1 Under Contamination", fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=6.6)

    # (c) Beta_cpl Sensitivity (Synthetic F1, A5 TPR, Real Latency TPR, Real FPR)
    bs = data["beta_sweep"]
    b_vals = [r["beta_cpl"] for r in bs]
    axes[2].plot(b_vals, [r["overall_f1"] for r in bs], "o-", color="#1d3557", lw=1.7, label="Synth Overall F1")
    axes[2].plot(b_vals, [r["a5_tpr"] for r in bs], "s--", color="#d62828", lw=1.7, label="Synth A5 Jitter TPR")
    axes[2].plot(b_vals, [r["real_latency_tpr"] for r in bs], "^-", color="#2a9d8f", lw=1.7, label="Real LORIA Lat. TPR")
    axes[2].axvline(0.55, color="#444444", linestyle=":", lw=1.3, label="Selected beta=0.55 (3.50% FPR)")
    axes[2].set_xlabel("Coupling Weight (beta_cpl)")
    axes[2].set_ylabel("Score / Detection Rate")
    axes[2].set_ylim(0.55, 1.04)
    axes[2].set_title("(c) Coupling Weight Trade-Off (Synth & Real)", fontweight="bold")
    axes[2].legend(loc="lower right", fontsize=6.8)

    fig.tight_layout()
    save_fig(fig, "fig4_sensitivity_robustness")


def make_fig5_systems(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=300)

    # (a) WAD Horizon Sensitivity p in {10, 20, 30}
    wad = data["wad_horizons"]
    p_vals = ["10", "20", "30"]
    models_wad = ["Isolation Forest", "Kitsune (KitNET)", "L-AE (14D MSE)", "Abl: Dual-Sub MSE", "Abl: 14D + Maha", "CF-CAD (Proposed)"]
    x = np.arange(len(p_vals))
    w = 0.13
    for i, m in enumerate(models_wad):
        vals = [wad[m][p] for p in p_vals]
        axes[0].bar(x + (i - 2.5) * w, vals, w, color=MODEL_COLORS[m], label=SHORT_LABELS[m])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["p = 10\n(1.0 s)", "p = 20\n(2.0 s)", "p = 30\n(3.0 s)"])
    axes[0].set_ylim(0.55, 1.18)
    axes[0].set_ylabel("Session WAD F1 (alpha = 0.8)")
    axes[0].set_title("(a) Session-Level WAD Horizon Sensitivity", fontweight="bold")
    axes[0].legend(loc="upper center", ncol=3, fontsize=6.4, frameon=True)

    # (b) Latency (Mean & p95) vs Clean F1 (Log-X)
    mb = data["main_benchmark"]
    for m, mk in zip(models_wad, ["s", "o", "^", "P", "v", "D"]):
        mean_us = mb[m]["mean_us"]
        p95_us = mb[m]["p95_us"]
        f1_v = mb[m]["f1"]
        axes[1].errorbar(
            mean_us, f1_v, xerr=[[0], [max(0.0, p95_us - mean_us)]],
            fmt=mk, color=MODEL_COLORS[m], markersize=6.8, capsize=3.5, label=SHORT_LABELS[m]
        )
    axes[1].axvline(1000.0, color="#d62828", linestyle="--", lw=1.4, label="1,000 us (1 ms) SLA")
    axes[1].set_xscale("log")
    axes[1].set_xlim(180, 35000)
    axes[1].set_ylim(0.62, 1.00)
    axes[1].set_xlabel("Pinned Single-Core Latency, batch=1 (us, log)")
    axes[1].set_ylabel("Clean Test F1-Score")
    axes[1].set_title("(b) Single-Core Latency (Mean/p95) vs. F1", fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=6.8)

    # (c) CPU Duty Cycle @ 100 Sessions & State Footprint (Dual Horizontal/Bar)
    short_names = [SHORT_LABELS[m] for m in models_wad]
    cpu_vals = [mb[m]["cpu_duty_100sess_pct"] for m in models_wad]
    state_vals = [mb[m]["state_footprint_kb"] for m in models_wad]
    y_pos = np.arange(len(models_wad))
    bars = axes[2].barh(y_pos, cpu_vals, height=0.55, color=[MODEL_COLORS[m] for m in models_wad], alpha=0.88)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(short_names)
    axes[2].set_xlim(0, 150)
    axes[2].set_xlabel("1-Core CPU Duty @ 100 Sessions (%)")
    axes[2].set_title("(c) CPU Load (1,000 win/s) & Model Size", fontweight="bold")
    for bar, cpu_v, st_v in zip(bars, cpu_vals, state_vals):
        axes[2].text(min(cpu_v + 2.0, 102.0), bar.get_y() + bar.get_height() / 2,
                     f"{cpu_v:.1f}% ({st_v:.1f} KB)", va="center", ha="left", fontsize=7.0)

    fig.tight_layout()
    save_fig(fig, "fig5_latency_resources")


def main() -> None:
    with open(JSON_IN, encoding="utf-8") as f:
        data = json.load(f)
    make_fig1_architecture()
    make_fig2_ecdf(data)
    make_fig3_detection(data)
    make_fig4_robustness(data)
    make_fig5_systems(data)
    print(f"Generated 5 publication figures (PDF + PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
