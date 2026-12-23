import numpy as np
from agentcertify_crc.conformal_crc import TrajectoryConformalRiskController
from agentcertify_crc.llm_backend import SyntheticBenchmarkSimulator


def test_loss_monotonicity_across_thresholds():
    sim = SyntheticBenchmarkSimulator(seed=123)
    dataset = sim.generate_dataset(n_samples=100, benchmark="bfcl")
    ctrl = TrajectoryConformalRiskController(alpha=0.10, beta=0.50)

    lambdas = np.linspace(0.0, 1.0, 50)
    for traj in dataset:
        losses = [ctrl.trajectory_loss(traj, float(lam)) for lam in lambdas]
        for idx in range(len(losses) - 1):
            assert losses[idx] <= losses[idx + 1] + 1e-12, (
                f"Monotonicity violated on {traj.task_id}: "
                f"L({lambdas[idx]})={losses[idx]} > L({lambdas[idx + 1]})={losses[idx + 1]}"
            )
