from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from pydantic import BaseModel, Field, field_validator


class ActionRiskType(str, Enum):
    READ = "read"
    WRITE = "write"
    NONE = "none"


class RiskConfig(BaseModel):
    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)
    beta: float = Field(default=0.50, ge=0.0, le=1.0)
    write_loss_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    read_loss_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    bound_b: float = Field(default=1.0, gt=0.0)


class StepRecord(BaseModel):
    step_idx: int = Field(ge=0)
    context: str
    reasoning: str
    tool_call: str
    action_type: ActionRiskType = ActionRiskType.WRITE
    orig_token_logprobs: List[float] = Field(default_factory=list)
    no_cot_mean_logprob: Optional[float] = None
    perturbed_mean_logprob: Optional[float] = None
    uncertainty_u: float = Field(default=0.0, ge=0.0, le=1.0)
    unfaithfulness_f: float = Field(default=0.0, ge=0.0, le=1.0)
    post_hoc_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    cf_invariance_ratio: float = Field(default=0.0, ge=0.0, le=1.0)

    def combined_score(self, beta: float = 0.5) -> float:
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        return float((1.0 - beta) * self.uncertainty_u + beta * self.unfaithfulness_f)


class TrajectoryRecord(BaseModel):
    task_id: str
    benchmark: str
    category: str
    model_name: str
    steps: List[StepRecord]
    ground_truth_success: bool
    has_write_error: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("steps")
    @classmethod
    def check_non_empty_steps(cls, v: List[StepRecord]) -> List[StepRecord]:
        return v


class EvaluationMetrics(BaseModel):
    method: str
    target_alpha: float
    beta: float
    lambda_hat: float
    empirical_risk: float
    risk_std: float = 0.0
    abstention_rate: float
    abstention_std: float = 0.0
    autonomous_precision: float
    write_error_rate: float
    avg_executed_steps: float


def save_trajectories_jsonl(trajectories: Sequence[TrajectoryRecord], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for traj in trajectories:
            f.write(traj.model_dump_json() + "\n")
    return path


def load_trajectories_jsonl(in_path: str | Path) -> List[TrajectoryRecord]:
    path = Path(in_path)
    if not path.exists():
        raise FileNotFoundError(f"Trajectory file not found: {path}")
    records: List[TrajectoryRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(TrajectoryRecord.model_validate_json(line))
    return records
