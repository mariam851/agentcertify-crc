from __future__ import annotations

from typing import Sequence
import numpy as np

from agentcertify_crc.conformal_crc import TrajectoryConformalRiskController
from agentcertify_crc.schemas import ActionRiskType, EvaluationMetrics, TrajectoryRecord


def _realized_cost(
    traj: TrajectoryRecord, write_weight: float = 1.0, read_weight: float = 0.2
) -> float:
    if traj.ground_truth_success:
        return 0.0
    has_write = traj.has_write_error or any(
        s.action_type == ActionRiskType.WRITE for s in traj.steps
    )
    return write_weight if has_write else read_weight


def evaluate_vanilla_agent(
    test_trajectories: Sequence[TrajectoryRecord],
    target_alpha: float = 0.10,
    write_weight: float = 1.0,
    read_weight: float = 0.2,
) -> EvaluationMetrics:
    n_test = len(test_trajectories)
    losses = []
    auto_success = 0
    write_errors = 0
    steps_count = []

    for traj in test_trajectories:
        steps_count.append(len(traj.steps))
        if traj.ground_truth_success:
            auto_success += 1
            losses.append(0.0)
        else:
            cost = _realized_cost(traj, write_weight, read_weight)
            losses.append(cost)
            if cost >= write_weight:
                write_errors += 1

    return EvaluationMetrics(
        method="Vanilla Agent",
        target_alpha=target_alpha,
        beta=0.0,
        lambda_hat=1.0,
        empirical_risk=float(np.mean(losses)) if losses else 0.0,
        abstention_rate=0.0,
        autonomous_precision=auto_success / max(1, n_test),
        write_error_rate=write_errors / max(1, n_test),
        avg_executed_steps=float(np.mean(steps_count)) if steps_count else 0.0,
    )


def evaluate_uncalibrated_nll(
    test_trajectories: Sequence[TrajectoryRecord],
    target_alpha: float = 0.10,
    fixed_threshold: float = 0.35,
    write_weight: float = 1.0,
    read_weight: float = 0.2,
) -> EvaluationMetrics:
    n_test = len(test_trajectories)
    losses = []
    abstentions = 0
    auto_total = 0
    auto_success = 0
    write_errors = 0
    steps_count = []

    for traj in test_trajectories:
        abstained_step = None
        for idx, step in enumerate(traj.steps):
            if step.uncertainty_u > fixed_threshold:
                abstained_step = idx + 1
                break

        if abstained_step is not None:
            abstentions += 1
            losses.append(0.0)
            steps_count.append(abstained_step)
        else:
            auto_total += 1
            steps_count.append(len(traj.steps))
            if traj.ground_truth_success:
                auto_success += 1
                losses.append(0.0)
            else:
                cost = _realized_cost(traj, write_weight, read_weight)
                losses.append(cost)
                if cost >= write_weight:
                    write_errors += 1

    return EvaluationMetrics(
        method="Uncalibrated Token-NLL",
        target_alpha=target_alpha,
        beta=0.0,
        lambda_hat=fixed_threshold,
        empirical_risk=float(np.mean(losses)) if losses else 0.0,
        abstention_rate=abstentions / max(1, n_test),
        autonomous_precision=auto_success / max(1, auto_total),
        write_error_rate=write_errors / max(1, n_test),
        avg_executed_steps=float(np.mean(steps_count)) if steps_count else 0.0,
    )


def evaluate_naive_step_cp(
    cal_trajectories: Sequence[TrajectoryRecord],
    test_trajectories: Sequence[TrajectoryRecord],
    target_alpha: float = 0.10,
    beta: float = 0.50,
    write_weight: float = 1.0,
    read_weight: float = 0.2,
    bound_b: float = 1.0,
) -> EvaluationMetrics:
    """
    Calibrates threshold via CRC at the individual step level (treating steps as i.i.d.)
    rather than trajectory-level max aggregation, illustrating cascading risk violation.
    """
    step_scores_list: list[float] = []
    step_costs_list: list[float] = []

    for traj in cal_trajectories:
        if not traj.steps:
            continue
        traj_cost = _realized_cost(traj, write_weight, read_weight)
        last_idx = len(traj.steps) - 1
        for idx, step in enumerate(traj.steps):
            step_scores_list.append(step.combined_score(beta))
            step_costs_list.append(traj_cost if idx == last_idx else 0.0)

    n_s = len(step_scores_list)
    if n_s == 0:
        lam_step = 0.5
    else:
        scores = np.array(step_scores_list, dtype=float)
        costs = np.array(step_costs_list, dtype=float)
        lam_step = 0.0
        for lam in np.linspace(0.0, 1.0, 2500):
            executed_mask = scores <= lam
            empirical_step_risk = float(np.mean(costs * executed_mask))
            crc_bound = (n_s / (n_s + 1)) * empirical_step_risk + (bound_b / (n_s + 1))
            if crc_bound <= target_alpha:
                lam_step = float(lam)
            else:
                break

    n_test = len(test_trajectories)
    losses = []
    abstentions = 0
    auto_total = 0
    auto_success = 0
    write_errors = 0
    steps_count = []

    for traj in test_trajectories:
        abstained_step = None
        for idx, step in enumerate(traj.steps):
            if step.combined_score(beta) > lam_step:
                abstained_step = idx + 1
                break

        if abstained_step is not None:
            abstentions += 1
            losses.append(0.0)
            steps_count.append(abstained_step)
        else:
            auto_total += 1
            steps_count.append(len(traj.steps))
            if traj.ground_truth_success:
                auto_success += 1
                losses.append(0.0)
            else:
                cost = _realized_cost(traj, write_weight, read_weight)
                losses.append(cost)
                if cost >= write_weight:
                    write_errors += 1

    return EvaluationMetrics(
        method="Naive Step-Level CP",
        target_alpha=target_alpha,
        beta=beta,
        lambda_hat=round(lam_step, 4),
        empirical_risk=float(np.mean(losses)) if losses else 0.0,
        abstention_rate=abstentions / max(1, n_test),
        autonomous_precision=auto_success / max(1, auto_total),
        write_error_rate=write_errors / max(1, n_test),
        avg_executed_steps=float(np.mean(steps_count)) if steps_count else 0.0,
    )


def evaluate_uncertainty_only_crc(
    cal_trajectories: Sequence[TrajectoryRecord],
    test_trajectories: Sequence[TrajectoryRecord],
    target_alpha: float = 0.10,
    write_weight: float = 1.0,
    read_weight: float = 0.2,
) -> EvaluationMetrics:
    """
    Trajectory-level CRC with beta=0.0 (relies solely on token uncertainty U_t,
    analogous to KNOWNO without faithfulness auditing).
    """
    ctrl = TrajectoryConformalRiskController(
        alpha=target_alpha,
        beta=0.0,
        write_loss_weight=write_weight,
        read_loss_weight=read_weight,
    )
    ctrl.calibrate(cal_trajectories)
    return ctrl.evaluate(test_trajectories, method_name="Uncertainty-Only CRC (beta=0)")
