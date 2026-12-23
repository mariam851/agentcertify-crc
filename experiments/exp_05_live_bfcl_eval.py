from __future__ import annotations

import copy
import json
import random
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

from agentcertify_crc.conformal_crc import TrajectoryConformalRiskController
from agentcertify_crc.schemas import TrajectoryRecord, load_trajectories_jsonl


def _prep_records(
    records: list[TrajectoryRecord], use_signal: str
) -> list[TrajectoryRecord]:
    """
    Prepares single-turn live BFCL records for CRC evaluation:
    - Model-initiated ABSTAIN bypasses execution auditing (score=0.0, loss=0.0).
    - Maps unfaithfulness_f to the selected faithfulness signal ('cf_inv' or 'combined_f').
    """
    out: list[TrajectoryRecord] = []
    for rec in records:
        r = copy.deepcopy(rec)
        called_fn = (r.metadata or {}).get("called_fn", "")
        step = r.steps[0]
        if called_fn == "ABSTAIN":
            step.uncertainty_u = 0.0
            step.unfaithfulness_f = 0.0
        elif use_signal == "cf_inv":
            step.unfaithfulness_f = step.cf_invariance_ratio
        out.append(r)
    return out


def _eval_vanilla(test_set: list[TrajectoryRecord]) -> dict:
    losses = [0.0 if t.ground_truth_success else 1.0 for t in test_set]
    model_abst = sum(1 for t in test_set if (t.metadata or {}).get("called_fn") == "ABSTAIN")
    exec_tot = len(test_set) - model_abst
    exec_ok = sum(
        1 for t in test_set
        if (t.metadata or {}).get("called_fn") != "ABSTAIN" and t.ground_truth_success
    )
    return {
        "risk": float(np.mean(losses)),
        "guardrail_abst": 0.0,
        "total_abst": model_abst / max(1, len(test_set)),
        "exec_precision": exec_ok / max(1, exec_tot),
        "lambda_hat": 1.0,
    }


def _eval_crc_live(
    cal_set: list[TrajectoryRecord],
    test_set: list[TrajectoryRecord],
    alpha: float,
    beta: float,
) -> dict:
    ctrl = TrajectoryConformalRiskController(
        alpha=alpha,
        beta=beta,
        write_loss_weight=1.0,
        read_loss_weight=1.0,
    )
    lam = ctrl.calibrate(cal_set)

    losses = []
    guardrail_abst = 0
    model_abst = 0
    exec_tot = 0
    exec_ok = 0

    for t in test_set:
        called_fn = (t.metadata or {}).get("called_fn", "")
        if called_fn == "ABSTAIN":
            model_abst += 1
            losses.append(0.0 if t.ground_truth_success else 1.0)
            continue

        score = t.steps[0].combined_score(beta)
        if score >= lam:
            guardrail_abst += 1
            losses.append(0.0)
        else:
            exec_tot += 1
            if t.ground_truth_success:
                exec_ok += 1
                losses.append(0.0)
            else:
                losses.append(1.0)

    n = max(1, len(test_set))
    return {
        "risk": float(np.mean(losses)),
        "guardrail_abst": guardrail_abst / n,
        "total_abst": (guardrail_abst + model_abst) / n,
        "exec_precision": exec_ok / max(1, exec_tot),
        "lambda_hat": float(lam),
    }


def main() -> None:
    data_path = Path("data/processed/bfcl_live_v2_Qwen2.5-7B-Instruct.jsonl")
    raw_records = load_trajectories_jsonl(data_path)
    records_cf = _prep_records(raw_records, use_signal="cf_inv")

    # Signal AUROC on executed calls (excluding model ABSTAIN)
    exec_raw = [r for r in raw_records if (r.metadata or {}).get("called_fn") != "ABSTAIN"]
    y = np.array([int(not r.ground_truth_success) for r in exec_raw])
    u = np.array([r.steps[0].uncertainty_u for r in exec_raw])
    cf = np.array([r.steps[0].cf_invariance_ratio for r in exec_raw])
    ph = np.array([r.steps[0].post_hoc_ratio for r in exec_raw])
    ft = np.array([r.steps[0].unfaithfulness_f for r in exec_raw])

    signal_stats = {
        "n_total": len(raw_records),
        "n_executed": len(exec_raw),
        "n_model_abstain": len(raw_records) - len(exec_raw),
        "n_errors": int(y.sum()),
        "auroc_u": float(roc_auc_score(y, u)),
        "auroc_cf_inv": float(roc_auc_score(y, cf)),
        "auroc_post_hoc": float(roc_auc_score(y, ph)),
        "auroc_ft_equal": float(roc_auc_score(y, ft)),
        "auroc_u_plus_cf_0.5": float(roc_auc_score(y, 0.5 * u + 0.5 * cf)),
    }

    alphas = [0.05, 0.10, 0.15]
    n_splits = 100
    n_cal = int(len(records_cf) * 0.40)  # 72 cal / 108 test
    rng = random.Random(42)

    methods = [
        ("Vanilla Qwen2.5-7B", None),
        ("Uncertainty-Only CRC ($\\beta=0$)", 0.0),
        ("AgentCertify-CRC ($\\beta=0.5$, $F_{\\text{cf}}$)", 0.5),
        ("Faithfulness-Only CRC ($\\beta=1.0$, $F_{\\text{cf}}$)", 1.0),
    ]

    summary_rows = []
    for alpha in alphas:
        buckets = {name: [] for name, _ in methods}
        for _ in range(n_splits):
            shuffled = list(records_cf)
            rng.shuffle(shuffled)
            cal_set = shuffled[:n_cal]
            test_set = shuffled[n_cal:]

            for name, beta in methods:
                if beta is None:
                    buckets[name].append(_eval_vanilla(test_set))
                else:
                    buckets[name].append(_eval_crc_live(cal_set, test_set, alpha, beta))

        for name, runs in buckets.items():
            summary_rows.append(
                {
                    "alpha": alpha,
                    "method": name,
                    "lambda_hat_mean": float(np.mean([r["lambda_hat"] for r in runs])),
                    "risk_mean": float(np.mean([r["risk"] for r in runs])),
                    "risk_std": float(np.std([r["risk"] for r in runs])),
                    "guardrail_abst_mean": float(np.mean([r["guardrail_abst"] for r in runs])),
                    "guardrail_abst_std": float(np.std([r["guardrail_abst"] for r in runs])),
                    "exec_precision_mean": float(np.mean([r["exec_precision"] for r in runs])),
                }
            )

    out_json = Path("results/live_bfcl_summary.json")
    out_json.write_text(
        json.dumps({"signals": signal_stats, "crc_eval": summary_rows}, indent=2),
        encoding="utf-8",
    )

    # Generate LaTeX table
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Live \texttt{Qwen2.5-7B-Instruct} evaluation on BFCL ($n=180$: 60 simple, 60 multiple, 60 irrelevance; 100 random 40/60 splits; binary task-failure loss $L_i \in \{0,1\}$). Model-initiated \texttt{ABSTAIN} calls bypass execution auditing. Bold indicates empirical risk $\le \alpha$.}",
        r"\label{tab:live_bfcl}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method & Target $\alpha$ & Empirical Risk $\downarrow$ & Guardrail Abst. $\downarrow$ & Exec. Precision $\uparrow$ & Avg. $\hat{\lambda}$ \\",
        r"\midrule",
    ]
    for r in summary_rows:
        risk_str = f"{r['risk_mean']:.3f} $\\pm$ {r['risk_std']:.3f}"
        if r["risk_mean"] <= r["alpha"] + 1e-9:
            risk_str = f"\\textbf{{{risk_str}}}"
        abst_str = f"{r['guardrail_abst_mean']:.3f} $\\pm$ {r['guardrail_abst_std']:.3f}"
        lines.append(
            f"{r['method']} & {r['alpha']:.2f} & {risk_str} & {abst_str} & "
            f"{r['exec_precision_mean']:.3f} & {r['lambda_hat_mean']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]

    out_tex = Path("results/tables/table3_live_bfcl.tex")
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved {out_json} and {out_tex}\n")
    print(out_tex.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
