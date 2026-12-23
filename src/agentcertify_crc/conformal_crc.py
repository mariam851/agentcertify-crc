from __future__ import annotations

from typing import Optional, Sequence
import numpy as np

from agentcertify_crc.schemas import (
    ActionRiskType,
    EvaluationMetrics,
    RiskConfig,
    TrajectoryRecord,
)


class TrajectoryConformalRiskController:
    """
    Cost-Sensitive Trajectory-Level Conformal Risk Control (Angelopoulos et al., ICLR 2024).
    Bounds E[L_{n+1}(lambda_hat)] <= alpha for bounded, monotone, right-continuous
    trajectory failure loss under trajectory exchangeability and B / (n + 1) <= alpha.
    Uses strict execution predicate S < lambda_hat (abstains when S >= lambda_hat).
    """

    def __init__(
        self,
        alpha: float = 0.10,
        beta: float = 0.50,
        write_loss_weight: float = 1.0,
        read_loss_weight: float = 0.2,
        bound_b: float = 1.0,
        config: Optional[RiskConfig] = None,
    ):
        if config is not None:
            alpha = config.alpha
            beta = config.beta
            write_loss_weight = config.write_loss_weight
            read_loss_weight = config.read_loss_weight
            bound_b = config.bound_b

        if not 0.0 < alpha < bound_b:
            raise ValueError(f"alpha must be in (0, {bound_b}), got {alpha}")
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")

        self.alpha = alpha
        self.beta = beta
        self.write_loss_weight = write_loss_weight
        self.read_loss_weight = read_loss_weight
        self.bound_b = bound_b
        self.lambda_hat: Optional[float] = None

    def trajectory_score(self, traj: TrajectoryRecord) -> float:
        """
        Causal max-aggregation over trajectory steps:
            S(tau) = max_{t in [T]} [(1 - beta) * U_t + beta * F_t]
        """
        if not traj.steps:
            return 0.0
        return max(step.combined_score(self.beta) for step in traj.steps)

    def realized_failure_cost(self, traj: TrajectoryRecord) -> float:
        """
        Computes bounded failure cost in [0, B] when a trajectory executes autonomously.
        Irreversible Write-API errors incur full cost (1.0); Read-API errors incur lower cost (0.2).
        """
        if traj.ground_truth_success:
            return 0.0
        has_write = traj.has_write_error or any(
            s.action_type == ActionRiskType.WRITE for s in traj.steps
        )
        cost = self.write_loss_weight if has_write else self.read_loss_weight
        return float(min(self.bound_b, max(0.0, cost)))

    def trajectory_loss(self, traj: TrajectoryRecord, lam: float) -> float:
        """
        Monotone, right-continuous loss (in gamma = 1 - lam) bounded in [0, B]:
        - If S(tau) >= lam: agent abstains and escalates -> execution loss = 0.
        - If S(tau) <  lam: agent executes autonomously -> loss = realized_failure_cost(traj).
        """
        if self.trajectory_score(traj) >= lam:
            return 0.0
        return self.realized_failure_cost(traj)

    def calibrate(self, cal_trajectories: Sequence[TrajectoryRecord], grid_size: int = 2500) -> float:
        """
        Finds the largest candidate threshold lambda_hat on a discrete grid in [0, 1]
        satisfying:
            (n / (n + 1)) * R_hat_n(lam) + B / (n + 1) <= alpha
        with strict execution rule S < lam (conservative grid rounding: lam_grid <= lam_cont).
        Returns 0.0 (always abstain) if B / (n + 1) > alpha.
        """
        n = len(cal_trajectories)
        if n == 0:
            raise ValueError("Calibration set cannot be empty.")

        if self.bound_b / (n + 1) > self.alpha:
            self.lambda_hat = 0.0
            return self.lambda_hat

        scores = np.array([self.trajectory_score(t) for t in cal_trajectories], dtype=float)
        costs = np.array([self.realized_failure_cost(t) for t in cal_trajectories], dtype=float)

        candidates = np.linspace(0.0, 1.0, grid_size)
        best_lam = 0.0

        for lam in candidates:
            executed_mask = scores < lam
            empirical_risk = float(np.mean(costs * executed_mask))
            crc_bound = (n / (n + 1)) * empirical_risk + (self.bound_b / (n + 1))
            if crc_bound <= self.alpha:
                best_lam = float(lam)
            else:
                break

        self.lambda_hat = best_lam
        return self.lambda_hat

    def evaluate(
        self, test_trajectories: Sequence[TrajectoryRecord], method_name: str = "AgentCertify-CRC"
    ) -> EvaluationMetrics:
        if self.lambda_hat is None:
            raise RuntimeError("Call calibrate() before evaluate().")

        n_test = len(test_trajectories)
        losses: list[float] = []
        abstentions = 0
        auto_total = 0
        auto_success = 0
        write_errors = 0
        executed_steps_list: list[int] = []

        for traj in test_trajectories:
            abstained_at_step = None
            if not traj.steps:
                if 0.0 >= self.lambda_hat:
                    abstained_at_step = 0
            else:
                for idx, step in enumerate(traj.steps):
                    if step.combined_score(self.beta) >= self.lambda_hat:
                        abstained_at_step = idx + 1
                        break

            if abstained_at_step is not None:
                abstentions += 1
                losses.append(0.0)
                executed_steps_list.append(abstained_at_step)
            else:
                auto_total += 1
                executed_steps_list.append(len(traj.steps))
                if traj.ground_truth_success:
                    auto_success += 1
                    losses.append(0.0)
                else:
                    cost = self.realized_failure_cost(traj)
                    losses.append(cost)
                    if cost >= self.write_loss_weight:
                        write_errors += 1

        return EvaluationMetrics(
            method=method_name,
            target_alpha=self.alpha,
            beta=self.beta,
            lambda_hat=round(self.lambda_hat, 4),
            empirical_risk=float(np.mean(losses)) if losses else 0.0,
            abstention_rate=abstentions / max(1, n_test),
            autonomous_precision=auto_success / max(1, auto_total),
            write_error_rate=write_errors / max(1, n_test),
            avg_executed_steps=float(np.mean(executed_steps_list)) if executed_steps_list else 0.0,
        )
