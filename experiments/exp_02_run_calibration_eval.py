from __future__ import annotations

import json
import random
from pathlib import Path
import numpy as np

from agentcertify_crc.baselines import (
    evaluate_naive_step_cp,
    evaluate_uncalibrated_nll,
    evaluate_uncertainty_only_crc,
    evaluate_vanilla_agent,
)
from agentcertify_crc.conformal_crc import TrajectoryConformalRiskController
from agentcertify_crc.llm_backend import SyntheticBenchmarkSimulator
from agentcertify_crc.schemas import TrajectoryRecord, load_trajectories_jsonl


def run_multi_split_evaluation(
    dataset: list[TrajectoryRecord],
    alpha_levels: list[float] | None = None,
    n_splits: int = 100,
    cal_ratio: float = 0.40,
    beta: float = 0.50,
    seed: int = 42,
) -> list[dict]:
    if alpha_levels is None:
        alpha_levels = [0.05, 0.10, 0.15]

    rng = random.Random(seed)
    n_cal = int(len(dataset) * cal_ratio)
    summary_rows: list[dict] = []

    for alpha in alpha_levels:
        method_buckets: dict[str, list[dict]] = {
            "Vanilla Agent": [],
            "Uncalibrated Token-NLL": [],
            "Naive Step-Level CP": [],
            "Uncertainty-Only CRC (beta=0)": [],
            f"AgentCertify-CRC (beta={beta})": [],
        }

        for _ in range(n_splits):
            shuffled = list(dataset)
            rng.shuffle(shuffled)
            cal_set = shuffled[:n_cal]
            test_set = shuffled[n_cal:]

            m_van = evaluate_vanilla_agent(test_set, target_alpha=alpha)
            m_nll = evaluate_uncalibrated_nll(test_set, target_alpha=alpha, fixed_threshold=0.35)
            m_step = evaluate_naive_step_cp(cal_set, test_set, target_alpha=alpha, beta=beta)
            m_unc = evaluate_uncertainty_only_crc(cal_set, test_set, target_alpha=alpha)

            ctrl = TrajectoryConformalRiskController(alpha=alpha, beta=beta)
            ctrl.calibrate(cal_set)
            m_ours = ctrl.evaluate(test_set, method_name=f"AgentCertify-CRC (beta={beta})")

            for key, m in zip(method_buckets.keys(), [m_van, m_nll, m_step, m_unc, m_ours]):
                method_buckets[key].append(m.model_dump())

        for method_name, runs in method_buckets.items():
            summary_rows.append(
                {
                    "alpha": alpha,
                    "method": method_name,
                    "lambda_hat_mean": float(np.mean([r["lambda_hat"] for r in runs])),
                    "risk_mean": float(np.mean([r["empirical_risk"] for r in runs])),
                    "risk_std": float(np.std([r["empirical_risk"] for r in runs])),
                    "abstention_mean": float(np.mean([r["abstention_rate"] for r in runs])),
                    "abstention_std": float(np.std([r["abstention_rate"] for r in runs])),
                    "precision_mean": float(np.mean([r["autonomous_precision"] for r in runs])),
                    "write_err_mean": float(np.mean([r["write_error_rate"] for r in runs])),
                    "avg_steps_mean": float(np.mean([r["avg_executed_steps"] for r in runs])),
                }
            )

    return summary_rows


def main() -> None:
    data_path = Path("data/processed/bfcl_Qwen2.5-7B-Instruct.jsonl")
    if data_path.exists():
        dataset = load_trajectories_jsonl(data_path)
    else:
        dataset = SyntheticBenchmarkSimulator(seed=42).generate_dataset(n_samples=800, benchmark="bfcl")

    results = run_multi_split_evaluation(dataset)
    out_path = Path("results/benchmark_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved multi-split evaluation summary to {out_path}")


if __name__ == "__main__":
    main()
