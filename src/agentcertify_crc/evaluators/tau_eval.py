from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

TAU_RETAIL_WRITE_TOOLS = {
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
}

TAU_AIRLINE_WRITE_TOOLS = {
    "book_reservation",
    "cancel_reservation",
    "send_certificate",
    "update_reservation_baggages",
    "update_reservation_flights",
    "update_reservation_passengers",
}


def is_tau_write_action(tool_name: str) -> bool:
    clean_name = tool_name.split("(")[0].strip()
    return clean_name in TAU_RETAIL_WRITE_TOOLS or clean_name in TAU_AIRLINE_WRITE_TOOLS


def _canonicalize_args(args: Dict[str, Any]) -> str:
    normalized: Dict[str, Any] = {}
    for k, v in sorted(args.items()):
        if isinstance(v, list) and all(isinstance(x, str) for x in v):
            normalized[k] = sorted(v)
        else:
            normalized[k] = v
    return json.dumps(normalized, sort_keys=True)


def evaluate_tau_trajectory(
    executed_write_actions: List[Dict[str, Any]],
    ground_truth_write_actions: List[Dict[str, Any]],
    final_agent_messages: List[str],
    expected_outputs: List[str],
) -> Tuple[bool, bool]:
    """
    Evaluates a tau-bench episode (Yao et al., 2024, Sec. 3):
      - r_action: final database write actions match unique ground-truth write sequence.
      - r_output: agent responses contain all required target strings.
    Returns (task_success, has_write_error).
    """
    pred_sigs = [
        (act.get("name", ""), _canonicalize_args(act.get("arguments", {})))
        for act in executed_write_actions
    ]
    gt_sigs = [
        (act.get("name", ""), _canonicalize_args(act.get("arguments", {})))
        for act in ground_truth_write_actions
    ]

    r_action = pred_sigs == gt_sigs
    has_write_error = not r_action

    combined_text = " ".join(final_agent_messages).lower()
    r_output = all(out.lower() in combined_text for out in expected_outputs)

    return (r_action and r_output), has_write_error


def compute_pass_hat_k(trial_outcomes: Sequence[Sequence[bool]], k: int) -> float:
    """
    Computes unbiased pass^k estimator across tasks (Yao et al., 2024, Sec. 3):
        pass^k = E_task [ comb(c, k) / comb(n, k) ]
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    scores: List[float] = []
    for outcomes in trial_outcomes:
        n = len(outcomes)
        if n < k:
            raise ValueError(f"Task has only {n} trials, cannot compute pass^{k}")
        c = sum(1 for ok in outcomes if ok)
        scores.append(0.0 if c < k else math.comb(c, k) / math.comb(n, k))

    return float(np.mean(scores)) if scores else 0.0
