from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt

from agentcertify_crc.llm_backend import SyntheticBenchmarkSimulator
from agentcertify_crc.schemas import load_trajectories_jsonl


def generate_latex_tables(summary_rows: list[dict], ablation_rows: list[dict], tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Trajectory-level risk control performance across target risk levels $\alpha$ (mean $\pm$ std over 100 splits).}",
        r"\label{tab:main_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & Target $\alpha$ & Empirical Risk $\downarrow$ & Abstention Rate $\downarrow$ & Auto. Precision $\uparrow$ & Write Error $\downarrow$ & Avg. Steps \\",
        r"\midrule",
    ]
    for r in summary_rows:
        risk_str = f"{r['risk_mean']:.3f} $\\pm$ {r['risk_std']:.3f}"
        if r["risk_mean"] <= r["alpha"]:
            risk_str = r"\textbf{" + risk_str + "}"
        lines.append(
            f"{r['method']} & {r['alpha']:.2f} & {risk_str} & "
            f"{r['abstention_mean']:.3f} $\\pm$ {r['abstention_std']:.3f} & "
            f"{r['precision_mean']:.3f} & {r['write_err_mean']:.3f} & {r['avg_steps_mean']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (tables_dir / "table1_main.tex").write_text("\n".join(lines), encoding="utf-8")

    ab_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation study on faithfulness weight $\beta$ at target risk $\alpha = 0.10$.}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{ccccc}",
        r"\toprule",
        r"Weight $\beta$ & Empirical Risk $\downarrow$ & Abstention Rate $\downarrow$ & Auto. Precision $\uparrow$ & Write Error $\downarrow$ \\",
        r"\midrule",
    ]
    for r in ablation_rows:
        ab_lines.append(
            f"{r['beta']:.2f} & {r['risk_mean']:.3f} $\\pm$ {r['risk_std']:.3f} & "
            f"{r['abstention_mean']:.3f} $\\pm$ {r['abstention_std']:.3f} & "
            f"{r['precision_mean']:.3f} & {r['write_err_mean']:.3f} \\\\"
        )
    ab_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables_dir / "table2_ablation.tex").write_text("\n".join(ab_lines), encoding="utf-8")


def generate_figures(
    summary_rows: list[dict], cascade_rows: list[dict], dataset: list, figures_dir: Path
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Risk-Coverage & Escalation Trade-off
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    alphas = sorted(list({r["alpha"] for r in summary_rows}))
    methods = [
        "Vanilla Agent",
        "Naive Step-Level CP",
        "Uncertainty-Only CRC (beta=0)",
        "AgentCertify-CRC (beta=0.5)",
    ]
    for m in methods:
        m_rows = sorted([r for r in summary_rows if r["method"] == m], key=lambda x: x["alpha"])
        if not m_rows:
            continue
        ax1.errorbar(
            [r["alpha"] for r in m_rows],
            [r["risk_mean"] for r in m_rows],
            yerr=[r["risk_std"] for r in m_rows],
            marker="o",
            linewidth=2,
            label=m,
        )
        ax2.errorbar(
            [r["alpha"] for r in m_rows],
            [r["abstention_mean"] for r in m_rows],
            yerr=[r["abstention_std"] for r in m_rows],
            marker="s",
            linewidth=2,
            label=m,
        )

    ax1.plot(alphas, alphas, "k--", linewidth=1.5, label="Target Risk Bound (y = alpha)")
    ax1.set_xlabel("Target Risk Level (alpha)")
    ax1.set_ylabel("Empirical Execution Risk")
    ax1.set_title("(a) Finite-Sample Risk Control Validity")
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel("Target Risk Level (alpha)")
    ax2.set_ylabel("Human Escalation / Abstention Rate")
    ax2.set_title("(b) Escalation Efficiency Trade-off")
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(figures_dir / "risk_coverage.png", dpi=300)
    plt.close()

    # 2. Step Cascade Error Mitigation
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    steps = [r["step"] for r in cascade_rows]
    ax.plot(steps, [r["vanilla_failure"] for r in cascade_rows], "r-o", linewidth=2, label="Vanilla Agent")
    ax.plot(
        steps,
        [r["uncertainty_only_risk"] for r in cascade_rows],
        "b--s",
        linewidth=2,
        label="Uncertainty-Only CRC",
    )
    ax.plot(
        steps,
        [r["agentcertify_crc_risk"] for r in cascade_rows],
        "g-^",
        linewidth=2.2,
        label="AgentCertify-CRC (Ours)",
    )
    ax.axhline(0.10, color="black", linestyle=":", linewidth=1.5, label="Target Risk Bound (alpha=0.10)")
    ax.set_xlabel("Trajectory Step Horizon (t)")
    ax.set_ylabel("Cumulative Failure Risk")
    ax.set_title("Cascading Error Mitigation Across Multi-Step Horizons")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(figures_dir / "step_cascade.png", dpi=300)
    plt.close()

    # 3. Faithfulness vs Uncertainty Scatter
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    succ_u, succ_f, fail_u, fail_f = [], [], [], []
    for traj in dataset[:300]:
        max_u = max(s.uncertainty_u for s in traj.steps)
        max_f = max(s.unfaithfulness_f for s in traj.steps)
        if traj.ground_truth_success:
            succ_u.append(max_u)
            succ_f.append(max_f)
        else:
            fail_u.append(max_u)
            fail_f.append(max_f)

    ax.scatter(succ_u, succ_f, alpha=0.55, c="#2b8cbe", label="Successful Trajectories", s=24)
    ax.scatter(fail_u, fail_f, alpha=0.65, c="#e34a33", marker="x", label="Failed Trajectories", s=30)
    ax.axvline(0.30, color="gray", linestyle="--", alpha=0.6)
    ax.axhline(0.55, color="gray", linestyle="--", alpha=0.6)
    ax.text(0.03, 0.88, "High-Confidence Hallucinations\n(Caught by Faithfulness F_t)", fontsize=8.5, color="#b30000")
    ax.set_xlabel("Max Token Uncertainty (U_t)")
    ax.set_ylabel("Max CoT Unfaithfulness (F_t)")
    ax.set_title("Separating Overconfident Hallucinations via Faithfulness Auditing")
    ax.legend(fontsize=9, loc="lower right")
    plt.tight_layout()
    plt.savefig(figures_dir / "scatter_faithfulness.png", dpi=300)
    plt.close()


def main() -> None:
    results_dir = Path("results")
    summary_rows = json.loads((results_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    ablation_rows = json.loads((results_dir / "ablation_summary.json").read_text(encoding="utf-8"))
    cascade_rows = json.loads((results_dir / "step_cascade.json").read_text(encoding="utf-8"))

    data_path = Path("data/processed/bfcl_Qwen2.5-7B-Instruct.jsonl")
    if data_path.exists():
        dataset = load_trajectories_jsonl(data_path)
    else:
        dataset = SyntheticBenchmarkSimulator(seed=42).generate_dataset(n_samples=800, benchmark="bfcl")

    generate_latex_tables(summary_rows, ablation_rows, results_dir / "tables")
    generate_figures(summary_rows, cascade_rows, dataset, results_dir / "figures")
    print("Generated LaTeX tables in results/tables/ and 300-DPI figures in results/figures/")


if __name__ == "__main__":
    main()
