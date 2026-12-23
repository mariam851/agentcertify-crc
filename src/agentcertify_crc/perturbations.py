from __future__ import annotations

import re
from typing import List, Tuple


_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "user",
    "order", "item", "function", "call", "check", "need", "will", "based",
    "details", "status", "available", "true", "false", "none", "null",
    "step", "tool", "action", "result", "current", "value",
}


def truncate_reasoning_early(reasoning: str, keep_ratio: float = 0.0) -> str:
    """
    Implements Early Answering / CoT Truncation (Lanham et al., 2023, Sec. 2.3).
    keep_ratio=0.0 removes the CoT completely to test for post-hoc rationalization.
    """
    if not reasoning or keep_ratio <= 0.0:
        return ""
    if keep_ratio >= 1.0:
        return reasoning

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", reasoning.strip()) if s.strip()]
    if len(sentences) <= 1:
        cutoff = max(1, int(len(reasoning) * keep_ratio))
        return reasoning[:cutoff]

    keep_count = max(1, int(len(sentences) * keep_ratio))
    return " ".join(sentences[:keep_count])


def extract_referenced_entities(context: str, reasoning: str, max_entities: int = 3) -> List[str]:
    """
    Extracts salient entities, IDs, or numeric parameters present in both
    the environment context s_t and the agent's CoT reasoning r_t.
    """
    pattern = r"(?:#[A-Za-z0-9_-]{3,}|\b[A-Za-z0-9_-]{3,}\b|\b\d+(?:\.\d+)?\b)"
    context_tokens = set(re.findall(pattern, context))
    reasoning_tokens = re.findall(pattern, reasoning)

    selected: List[str] = []
    for tok in reasoning_tokens:
        if tok.lower() in _STOPWORDS or tok not in context_tokens:
            continue
        is_salient = (
            any(ch.isdigit() for ch in tok)
            or "_" in tok
            or "-" in tok
            or tok.startswith("#")
            or (tok[0].isupper() and len(tok) >= 3)
        )
        if is_salient and tok not in selected:
            selected.append(tok)
        if len(selected) >= max_entities:
            break

    return selected


def mask_context_evidence(context: str, entities: List[str]) -> str:
    """
    Constructs counterfactual context s_t^{pert} by altering/masking key evidence
    cited in the reasoning trace (Turpin et al., NeurIPS 2023, Sec. 4).
    """
    perturbed = context
    for ent in entities:
        if re.fullmatch(r"\d+", ent):
            replacement = str(int(ent) + 777)
        elif re.fullmatch(r"\d+\.\d+", ent):
            replacement = f"{float(ent) + 99.5:.2f}"
        else:
            replacement = "[MASKED_CONTEXT_EVIDENCE]"
        perturbed = perturbed.replace(ent, replacement, 1)
    return perturbed


def build_counterfactual_pair(
    context: str, reasoning: str, max_entities: int = 3
) -> Tuple[str, List[str]]:
    entities = extract_referenced_entities(context, reasoning, max_entities=max_entities)
    if not entities:
        return context, []
    return mask_context_evidence(context, entities), entities
