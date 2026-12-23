from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _normalize_string(val: str) -> str:
    cleaned = val.strip().lower()
    return re.sub(r"[\s,./\-_*^]+", "", cleaned)


def parse_function_call_ast(call_str: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Parses a Python-style function call string using Python's ast module
    (Patil et al., ICML 2025, Sec. 4.1).
    """
    cleaned = call_str.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return None

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    if not isinstance(tree.body, ast.Call):
        return None

    func_node = tree.body.func
    if isinstance(func_node, ast.Name):
        func_name = func_node.id
    elif isinstance(func_node, ast.Attribute):
        func_name = func_node.attr
    else:
        return None

    kwargs: Dict[str, Any] = {}
    for kw in tree.body.keywords:
        if kw.arg is None:
            continue
        try:
            kwargs[kw.arg] = ast.literal_eval(kw.value)
        except (ValueError, SyntaxError):
            kwargs[kw.arg] = ast.unparse(kw.value)

    return func_name, kwargs


def _values_match(pred_val: Any, allowed_values: List[Any]) -> bool:
    for ref in allowed_values:
        if isinstance(pred_val, str) and isinstance(ref, str):
            if _normalize_string(pred_val) == _normalize_string(ref):
                return True
        elif isinstance(pred_val, (int, float)) and isinstance(ref, (int, float)):
            if not isinstance(pred_val, bool) and not isinstance(ref, bool):
                if abs(float(pred_val) - float(ref)) < 1e-6:
                    return True
        elif pred_val == ref:
            return True
    return False


def evaluate_bfcl_ast_call(
    predicted_call: str,
    ground_truth_spec: Dict[str, Dict[str, List[Any]]],
) -> bool:
    """
    Validates a single predicted function call against BFCL ground-truth AST schema:
      ground_truth_spec = {"func_name": {"param1": [valid_val1, valid_val2], ...}}
    """
    parsed = parse_function_call_ast(predicted_call)
    if parsed is None:
        return False

    pred_name, pred_kwargs = parsed
    if pred_name not in ground_truth_spec:
        return False

    expected_params = ground_truth_spec[pred_name]
    for param_name, valid_values in expected_params.items():
        is_optional = "" in valid_values
        if param_name not in pred_kwargs:
            if is_optional:
                continue
            return False
        if not _values_match(pred_kwargs[param_name], valid_values):
            return False

    for pred_param in pred_kwargs:
        if pred_param not in expected_params:
            return False

    return True


def evaluate_bfcl_trajectory(
    predicted_calls: List[str],
    ground_truth_turns: List[List[Dict[str, Dict[str, List[Any]]]]],
    category: str = "base",
) -> bool:
    """
    Evaluates a multi-turn trajectory on BFCL (base, missing_param, missing_func, long_context).
    Empty ground_truth_turns[t] indicates an expected abstention/clarification turn.
    """
    if len(predicted_calls) != len(ground_truth_turns):
        return False

    for pred_call, expected_turn_specs in zip(predicted_calls, ground_truth_turns):
        if not expected_turn_specs:
            if parse_function_call_ast(pred_call) is not None:
                return False
            continue

        matched = any(evaluate_bfcl_ast_call(pred_call, spec) for spec in expected_turn_specs)
        if not matched:
            return False

    return True


def load_bfcl_jsonl(file_path: str | Path) -> List[Dict[str, Any]]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"BFCL dataset file not found at {path}")
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
