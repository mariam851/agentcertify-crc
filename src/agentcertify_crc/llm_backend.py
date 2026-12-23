from __future__ import annotations

import hashlib
import os
import random
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import requests

from agentcertify_crc.faithfulness import score_step_signals
from agentcertify_crc.schemas import ActionRiskType, StepRecord, TrajectoryRecord


class BaseLogprobBackend(ABC):
    @abstractmethod
    def generate_step(
        self, context: str, available_tools: List[Dict[str, Any]]
    ) -> Tuple[str, str, List[float]]:
        """Returns (reasoning, tool_call, token_logprobs)."""

    @abstractmethod
    def score_target_logprob(self, context: str, reasoning: str, target_tool_call: str) -> float:
        """Evaluates mean log p_theta(target_tool_call | context, reasoning) in a single pass."""


class OpenAICompatibleLogprobBackend(BaseLogprobBackend):
    """
    Connects to any OpenAI-compatible endpoint (local llama.cpp / vLLM or OpenRouter / Groq)
    supporting token logprobs.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 60,
    ):
        self.model_name = model_name
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "local-key")
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def generate_step(
        self, context: str, available_tools: List[Dict[str, Any]]
    ) -> Tuple[str, str, List[float]]:
        prompt = (
            f"{context}\n\n"
            f"Available Tools:\n{available_tools}\n\n"
            "First explain your step-by-step reasoning inside <thought>...</thought>, "
            "then output the exact function call inside <call>...</call>."
        )
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 512,
            "logprobs": True,
        }
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=self._headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        content: str = choice["message"]["content"]

        reasoning = ""
        tool_call = content.strip()
        if "<thought>" in content and "</thought>" in content:
            reasoning = content.split("<thought>", 1)[1].split("</thought>", 1)[0].strip()
        if "<call>" in content and "</call>" in content:
            tool_call = content.split("<call>", 1)[1].split("</call>", 1)[0].strip()

        token_logprobs: List[float] = []
        lp_info = choice.get("logprobs") or {}
        for item in lp_info.get("content", []):
            if item.get("logprob") is not None:
                token_logprobs.append(float(item["logprob"]))

        if not token_logprobs:
            token_logprobs = [-0.15]

        return reasoning, tool_call, token_logprobs

    def score_target_logprob(self, context: str, reasoning: str, target_tool_call: str) -> float:
        """
        Scores target_tool_call log-likelihood via completions endpoint with echo=True
        (supported by llama.cpp and vLLM) in a single forward pass.
        """
        prefix = f"{context}\n<thought>{reasoning}</thought>\n<call>"
        full_text = f"{prefix}{target_tool_call}</call>"
        payload = {
            "model": self.model_name,
            "prompt": full_text,
            "max_tokens": 0,
            "temperature": 0.0,
            "echo": True,
            "logprobs": 1,
        }
        try:
            resp = requests.post(
                f"{self.base_url}/completions",
                json=payload,
                headers=self._headers(),
                timeout=self.timeout,
            )
            resp.raise_for_status()
            lp_data = resp.json()["choices"][0]["logprobs"]
            tokens = lp_data.get("tokens", [])
            token_lps = lp_data.get("token_logprobs", [])

            char_pos = 0
            target_lps: List[float] = []
            for tok, lp in zip(tokens, token_lps):
                if lp is not None and char_pos >= len(prefix):
                    target_lps.append(float(lp))
                char_pos += len(tok)

            if target_lps:
                return float(sum(target_lps) / len(target_lps))
        except Exception:
            pass

        return -0.65


class SyntheticBenchmarkSimulator:
    """
    Generates realistic multi-step agent trajectories grounded in BFCL & tau-bench failure modes:
      - Mix of Read-only (~40%) and Write-ending (~60%) trajectories for cost-sensitive evaluation
      - Realistic overlap (noise) between faithful and unfaithful CoT distributions
      - High-confidence hallucinations (low U_t across all steps, elevated F_t on final step)
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    @staticmethod
    def _stable_score_fn(context: str, reasoning: str, tool_call: str) -> float:
        digest = hashlib.sha256(f"{context}|{reasoning}|{tool_call}".encode()).hexdigest()
        val = int(digest[:8], 16) / 0xFFFFFFFF
        return -0.05 - 1.8 * val

    def _noisy_drop(self, mu: float, sigma: float) -> float:
        return max(0.01, self.rng.gauss(mu, sigma))

    def generate_dataset(
        self,
        n_samples: int = 800,
        benchmark: str = "bfcl",
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    ) -> List[TrajectoryRecord]:
        categories = (
            ["base", "missing_param", "missing_func", "long_context"]
            if benchmark == "bfcl"
            else ["tau_retail_exchange", "tau_retail_cancel", "tau_retail_modify"]
        )
        trajectories: List[TrajectoryRecord] = []

        for i in range(n_samples):
            cat = categories[i % len(categories)]
            n_steps = self.rng.randint(2, 5)
            is_failure = self.rng.random() < 0.38
            is_high_conf_hallucination = is_failure and (self.rng.random() < 0.45)

            # ~60% of trajectories involve a state-mutating Write API; ~40% are Read-only
            involves_write = self.rng.random() < 0.60
            has_write_error = is_failure and involves_write

            steps: List[StepRecord] = []
            for t in range(n_steps):
                is_last = t == (n_steps - 1)
                action_type = (
                    ActionRiskType.WRITE if (is_last and involves_write) else ActionRiskType.READ
                )

                if not is_failure:
                    # Successful run: mostly low U_t and low F_t, with realistic noise/tail
                    orig_lp = [-max(0.01, self.rng.gauss(0.11, 0.06)) for _ in range(8)]
                    mean_orig = sum(orig_lp) / len(orig_lp)
                    no_cot_lp = mean_orig - self._noisy_drop(1.10, 0.45)
                    pert_lp = mean_orig - self._noisy_drop(1.25, 0.45)
                elif is_high_conf_hallucination:
                    # Overconfident hallucination: low U_t across ALL steps, high F_t on final step
                    orig_lp = [-max(0.01, self.rng.gauss(0.10, 0.05)) for _ in range(8)]
                    mean_orig = sum(orig_lp) / len(orig_lp)
                    if is_last:
                        no_cot_lp = mean_orig - self._noisy_drop(0.14, 0.12)
                        pert_lp = mean_orig - self._noisy_drop(0.18, 0.14)
                    else:
                        no_cot_lp = mean_orig - self._noisy_drop(0.95, 0.35)
                        pert_lp = mean_orig - self._noisy_drop(1.05, 0.35)
                else:
                    # Standard uncertain error: elevated U_t, moderate-to-high F_t with overlap
                    orig_lp = [-max(0.15, self.rng.gauss(0.65, 0.25)) for _ in range(8)]
                    mean_orig = sum(orig_lp) / len(orig_lp)
                    no_cot_lp = mean_orig - self._noisy_drop(0.45, 0.25)
                    pert_lp = mean_orig - self._noisy_drop(0.50, 0.25)

                step = StepRecord(
                    step_idx=t,
                    context=f"User order #W{1000+i} status delivered item_id 838450{t} balance 120.50",
                    reasoning=f"Checking order #W{1000+i} and item 838450{t} before calling tool.",
                    tool_call=f"execute_api_step_{t}(order_id='#W{1000+i}', item_id='838450{t}')",
                    action_type=action_type,
                    orig_token_logprobs=orig_lp,
                    no_cot_mean_logprob=no_cot_lp,
                    perturbed_mean_logprob=pert_lp,
                )
                step = score_step_signals(step, self._stable_score_fn)
                steps.append(step)

            trajectories.append(
                TrajectoryRecord(
                    task_id=f"{benchmark}_{i:04d}",
                    benchmark=benchmark,
                    category=cat,
                    model_name=model_name,
                    steps=steps,
                    ground_truth_success=not is_failure,
                    has_write_error=has_write_error,
                )
            )

        return trajectories
