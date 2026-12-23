import random
import numpy as np

from agentcertify_crc.baselines import evaluate_uncertainty_only_crc
from agentcertify_crc.conformal_crc import TrajectoryConformalRiskController
from agentcertify_crc.llm_backend import SyntheticBenchmarkSimulator


def test_finite_sample_risk_control_guarantee():
    sim = SyntheticBenchmarkSimulator(seed=42)
    dataset = sim.generate_dataset(n_samples=600, benchmark="tau_retail")

    target_alpha = 0.10
    rng = random.Random(42)
    empirical_risks = []

    for _ in range(30):
        shuffled = list(dataset)
        rng.shuffle(shuffled)
        cal_set, test_set = shuffled[:250], shuffled[250:]

        ctrl = TrajectoryConformalRiskController(alpha=target_alpha, beta=0.50)
        ctrl.calibrate(cal_set)
        metrics = ctrl.evaluate(test_set)
        empirical_risks.append(metrics.empirical_risk)

    mean_risk = float(np.mean(empirical_risks))
    assert mean_risk <= target_alpha, f"Expected mean risk <= {target_alpha}, got {mean_risk:.4f}"


def test_faithfulness_reduces_abstention_over_uncertainty_only():
    sim = SyntheticBenchmarkSimulator(seed=99)
    dataset = sim.generate_dataset(n_samples=600, benchmark="bfcl")

    target_alpha = 0.10
    rng = random.Random(99)
    full_risks, full_absts, unc_absts = [], [], []

    for _ in range(20):
        shuffled = list(dataset)
        rng.shuffle(shuffled)
        cal_set, test_set = shuffled[:250], shuffled[250:]

        ctrl_full = TrajectoryConformalRiskController(alpha=target_alpha, beta=0.50)
        ctrl_full.calibrate(cal_set)
        m_full = ctrl_full.evaluate(test_set)

        m_unc_only = evaluate_uncertainty_only_crc(cal_set, test_set, target_alpha=target_alpha)

        full_risks.append(m_full.empirical_risk)
        full_absts.append(m_full.abstention_rate)
        unc_absts.append(m_unc_only.abstention_rate)

    assert float(np.mean(full_risks)) <= target_alpha + 0.015
    assert float(np.mean(full_absts)) < float(np.mean(unc_absts))
