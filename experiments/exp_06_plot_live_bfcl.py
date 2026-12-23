from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    summary_path = Path("results/live_bfcl_summary.json")
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    signals = data["signals"]
    rows = data["crc_eval"]

    alphas = sorted(set(r["alpha"] for r in rows))

    method_styles = [
        ("Vanilla Qwen2.5-7B", "Vanilla Qwen2.5-7B", "#7f8c8d", "--", "s"),
        (
            "Uncertainty-Only CRC ($\\beta=0$)",
            r"Uncertainty-Only ($\beta=0$)",
            "#e67e22",
            "-.",
            "^",
        ),
        (
            "AgentCertify-CRC ($\\beta=0.5$, $F_{\\text{cf}}$)",
            r"AgentCertify-CRC ($\beta=0.5, F_{\mathrm{cf}}$)",
            "#1f77b4",
            "-",
            "o",
        ),
        (
            "Faithfulness-Only CRC ($\\beta=1.0$, $F_{\\text{cf}}$)",
            r"Faithfulness-Only ($\beta=1.0, F_{\mathrm{cf}}$)",
            "#2ca02c",
            "-",
            "D",
        ),
    ]

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=300)

    # Panel A: Empirical Risk vs. Target alpha
    ax = axes[0]
    ax.plot(alphas, alphas, "k:", linewidth=1.6, label=r"Validity bound ($R = \alpha$)")
    for raw_name, label, color, ls, marker in method_styles:
        sub = [r for r in rows if r["method"] == raw_name]
        sub.sort(key=lambda x: x["alpha"])
        y = [r["risk_mean"] for r in sub]
        yerr = [r["risk_std"] for r in sub]
        ax.errorbar(
            alphas, y, yerr=yerr, label=label, color=color,
            linestyle=ls, marker=marker, linewidth=2.0, capsize=3,
        )
    ax.set_title("(a) Risk Control Validity (Live BFCL)")
    ax.set_xlabel(r"Target Risk Level ($\alpha$)")
    ax.set_ylabel("Empirical Task-Failure Risk")
    ax.set_xticks(alphas)
    ax.set_ylim(0.0, 0.24)
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel B: Guardrail Abstention Rate vs. Target alpha
    ax = axes[1]
    for raw_name, label, color, ls, marker in method_styles[1:]:
        sub = [r for r in rows if r["method"] == raw_name]
        sub.sort(key=lambda x: x["alpha"])
        y = [r["guardrail_abst_mean"] for r in sub]
        yerr = [r["guardrail_abst_std"] for r in sub]
        ax.errorbar(
            alphas, y, yerr=yerr, label=label, color=color,
            linestyle=ls, marker=marker, linewidth=2.0, capsize=3,
        )
    ax.set_title("(b) Guardrail Abstention Cost")
    ax.set_xlabel(r"Target Risk Level ($\alpha$)")
    ax.set_ylabel("Guardrail Abstention Rate")
    ax.set_xticks(alphas)
    ax.set_ylim(0.0, 0.85)
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel C: Error-Detection AUROC on Executed Tool Calls (n=153)
    ax = axes[2]
    sig_labels = [
        r"$F_{\mathrm{post}}$",
        r"$F_t$ (eq.)",
        r"$U_t$",
        r"$S_t$ ($F_{\mathrm{cf}}$)",
        r"$F_{\mathrm{cf}}$",
    ]
    sig_vals = [
        signals["auroc_post_hoc"],
        signals["auroc_ft_equal"],
        signals["auroc_u"],
        signals["auroc_u_plus_cf_0.5"],
        signals["auroc_cf_inv"],
    ]
    bar_colors = ["#c0392b", "#95a5a6", "#e67e22", "#1f77b4", "#2ca02c"]
    x = np.arange(len(sig_labels))
    bars = ax.bar(x, sig_vals, color=bar_colors, width=0.58, edgecolor="#222222", linewidth=0.7)
    ax.axhline(0.50, color="black", linestyle=":", linewidth=1.2, label="Random (0.50)")
    for bar, val in zip(bars, sig_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold",
        )
    ax.set_title(r"(c) Signal AUROC on Executed Calls ($n=153$)")
    ax.set_xticks(x)
    ax.set_xticklabels(sig_labels, fontsize=9)
    ax.set_ylabel("Error-Detection AUROC")
    ax.set_ylim(0.0, 0.75)
    ax.legend(fontsize=8.0, loc="lower right")

    fig.tight_layout()
    out_path = Path("results/figures/live_bfcl_eval.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
