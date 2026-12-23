from __future__ import annotations

import json
import random
from pathlib import Path
import numpy as np

from agentcertify_crc.conformal_crc import TrajectoryConformalRiskController
from agentcertify_crc.llm_backend import SyntheticBenchmarkSimulator
from agentcertify_crc.schemas import TrajectoryRecord, load_trajectories_jsonl


def run_beta_ablation(
    dataset: list[TrajectoryRecord], alpha: float = 0.10, n_splits: int = 50, seed: int = 42
) -> list[dict]:
    rng = random.Random(seed)
    n_cal = int(len(dataset) * 0.40)
    betas = [0.0, 0.25, 0.50, 0.75, 1.0]
    ablation_rows: list[dict] = []

    for beta in betas:
        risks, absts, precs, write_errs = [], [], [], []
        for _ in range(n_splits):
            shuffled = list(dataset)
            rng.shuffle(shuffled)
            cal_set, test_set = shuffled[:n_cal], shuffled[n_cal:]

            ctrl = TrajectoryConformalRiskController(alpha=alpha, beta=beta)
            ctrl.calibrate(cal_set)
            m = ctrl.evaluate(test_set)
            risks.append(m.empirical_risk)
            absts.append(m.abstention_rate)
            precs.append(m.autonomous_precision)
            write_errs.append(m.write_error_rate)

        ablation_rows.append(
            {
                "beta": beta,
                "alpha": alpha,
                "risk_mean": float(np.mean(risks)),
                "risk_std": float(np.std(risks)),
                "abstention_mean": float(np.mean(absts)),
                "abstention_std": float(np.std(absts)),
                "precision_mean": float(np.mean(precs)),
                "write_err_mean": float(np.mean(write_errs)),
            }
        )

    return ablation_rows


def run_step_cascade_analysis(
    dataset: list[TrajectoryRecord], alpha: float = 0.10, beta: float = 0.50
) -> list[dict]:
    n_cal = int(len(dataset) * 0.40)
    cal_set, test_set = dataset[:n_cal], dataset[n_cal:]

    ctrl_ours = TrajectoryConformalRiskController(alpha=alpha, beta=beta)
    ctrl_ours.calibrate(cal_set)

    ctrl_unc = TrajectoryConformalRiskController(alpha=alpha, beta=0.0)
    ctrl_unc.calibrate(cal_set)

    max_len = max(len(t.steps) for t in test_set)
    cascade_rows: list[dict] = []

    for step_horizon in range(1, max_len + 1):
        subset = [t for t in test_set if len(t.steps) >= step_horizon]
        if not subset:
            continue
        vanilla_fail = np.mean([0.0 if t.ground_truth_success else 1.0 for t in subset])
        unc_risk = ctrl_unc.evaluate(subset).empirical_risk
        ours_risk = ctrl_ours.evaluate(subset).empirical_risk
        cascade_rows.append(
            {
                "step": step_horizon,
                "vanilla_failure": float(vanilla_fail),
                "uncertainty_only_risk": float(unc_risk),
                "agentcertify_crc_risk": float(ours_risk),
            }
        )

    return cascade_rows


def main() -> None:
    data_path = Path("data/processed/bfcl_Qwen2.5-7B-Instruct.jsonl")
    if data_path.exists():
        dataset = load_trajectories_jsonl(data_path)
    else:
        dataset = SyntheticBenchmarkSimulator(seed=42).generate_dataset(n_samples=800, benchmark="bfcl")

    ablation = run_beta_ablation(dataset)
    cascade = run_step_cascade_analysis(dataset)

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_summary.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")
    (out_dir / "step_cascade.json").write_text(json.dumps(cascade, indent=2), encoding="utf-8")
    print("Saved ablation_summary.json and step_cascade.json in results/")


if __name__ == "__main__":
    main()
