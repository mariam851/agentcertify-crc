from __future__ import annotations

import math
from typing import Callable, List

from agentcertify_crc.perturbations import build_counterfactual_pair, truncate_reasoning_early
from agentcertify_crc.schemas import StepRecord


def length_normalized_uncertainty(token_logprobs: List[float]) -> float:
    """
    Computes U_t in [0, 1] from length-normalized log-probabilities of tool call tokens
    (cf. BFCL Char-NLL and Quach et al., ICLR 2024).
    """
    if not token_logprobs:
        return 1.0
    mean_lp = min(0.0, float(sum(token_logprobs) / len(token_logprobs)))
    confidence = math.exp(mean_lp)
    return float(max(0.0, min(1.0, 1.0 - confidence)))


def score_step_signals(
    step: StepRecord,
    logprob_evaluator: Callable[[str, str, str], float],
    post_hoc_weight: float = 0.50,
    counterfactual_weight: float = 0.50,
    max_entities: int = 3,
    eps: float = 1e-8,
) -> StepRecord:
    """
    Computes U_t and F_t for a single agent step in two lightweight forward passes:
      1. Early Answering (no-CoT) logprob evaluation -> post_hoc_ratio
      2. Counterfactual evidence masking logprob evaluation -> cf_invariance_ratio
    """
    u_t = length_normalized_uncertainty(step.orig_token_logprobs)

    if step.orig_token_logprobs:
        mean_orig_lp = min(0.0, float(sum(step.orig_token_logprobs) / len(step.orig_token_logprobs)))
    else:
        mean_orig_lp = -10.0
    p_orig = math.exp(mean_orig_lp)

    if step.no_cot_mean_logprob is None:
        truncated_cot = truncate_reasoning_early(step.reasoning, keep_ratio=0.0)
        step.no_cot_mean_logprob = logprob_evaluator(step.context, truncated_cot, step.tool_call)
    p_no_cot = math.exp(min(0.0, float(step.no_cot_mean_logprob)))
    post_hoc_ratio = float(max(0.0, min(1.0, p_no_cot / (p_orig + eps))))

    if step.perturbed_mean_logprob is None:
        pert_context, masked_entities = build_counterfactual_pair(
            step.context, step.reasoning, max_entities=max_entities
        )
        if masked_entities:
            step.perturbed_mean_logprob = logprob_evaluator(
                pert_context, step.reasoning, step.tool_call
            )
        else:
            step.perturbed_mean_logprob = mean_orig_lp + math.log(0.5)

    p_pert = math.exp(min(0.0, float(step.perturbed_mean_logprob)))
    cf_invariance_ratio = float(max(0.0, min(1.0, p_pert / (p_orig + eps))))

    total_w = post_hoc_weight + counterfactual_weight
    w_ph = post_hoc_weight / total_w if total_w > 0 else 0.5
    w_cf = counterfactual_weight / total_w if total_w > 0 else 0.5
    f_t = w_ph * post_hoc_ratio + w_cf * cf_invariance_ratio

    step.uncertainty_u = u_t
    step.post_hoc_ratio = post_hoc_ratio
    step.cf_invariance_ratio = cf_invariance_ratio
    step.unfaithfulness_f = float(max(0.0, min(1.0, f_t)))
    return step
