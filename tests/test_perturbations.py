from agentcertify_crc.perturbations import (
    build_counterfactual_pair,
    extract_referenced_entities,
    truncate_reasoning_early,
)


def test_early_answering_truncation():
    cot = "First check order #W2890441. Second verify item 838450. Finally call exchange."
    assert truncate_reasoning_early(cot, keep_ratio=0.0) == ""
    assert truncate_reasoning_early(cot, keep_ratio=1.0) == cot
    partial = truncate_reasoning_early(cot, keep_ratio=0.5)
    assert len(partial) < len(cot) and "First check" in partial


def test_counterfactual_entity_extraction_and_masking():
    context = "Order #W2890441 for user mei_davis_8935 has balance 54.04 and status delivered."
    reasoning = "Based on order #W2890441 and balance 54.04 for mei_davis_8935, I will return it."

    entities = extract_referenced_entities(context, reasoning, max_entities=3)
    assert "#W2890441" in entities
    assert "54.04" in entities

    pert_context, masked = build_counterfactual_pair(context, reasoning, max_entities=3)
    assert len(masked) >= 2
    assert pert_context != context
    assert "#W2890441" not in pert_context
