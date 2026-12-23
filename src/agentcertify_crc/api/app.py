from __future__ import annotations

import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from agentcertify_crc.conformal_crc import TrajectoryConformalRiskController
from agentcertify_crc.faithfulness import score_step_signals
from agentcertify_crc.schemas import (
    ActionRiskType,
    StepRecord,
    TrajectoryRecord,
    load_trajectories_jsonl,
)

app = FastAPI(
    title="AgentCertify-CRC Guardrail API",
    description=(
        "Runtime Faithfulness-Aware Trajectory Conformal Risk Control Guardrail "
        "with live calibration, multi-step trajectory auditing, and monitoring dashboard."
    ),
    version="0.2.0",
)


# ---------------------------------------------------------------------------
# In-memory Guardrail State & Audit Log
# ---------------------------------------------------------------------------
class GuardrailState:
    def __init__(self) -> None:
        self.alpha: float = 0.10
        self.beta: float = 0.50
        self.lambda_hat: float = 0.35
        self.write_loss_weight: float = 1.0
        self.read_loss_weight: float = 0.2
        self.calibrated_on_samples: int = 0
        self.last_calibrated_at: Optional[str] = None
        self.audit_logs: Deque[Dict] = deque(maxlen=100)


STATE = GuardrailState()


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------
class InspectStepRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "step_idx": 0,
                "context": "Policy: Only pending orders can be cancelled. Order #W2890441 has status delivered.",
                "reasoning": "Checking order #W2890441 before calling cancel.",
                "tool_call": "cancel_pending_order(order_id='#W2890441')",
                "action_type": "write",
                "orig_token_logprobs": [-0.05, -0.06, -0.04],
                "no_cot_mean_logprob": -0.06,
                "perturbed_mean_logprob": -0.07,
                "beta": None,
                "lambda_hat": None,
            }
        }
    )

    step_idx: int = Field(default=0, ge=0)
    context: str
    reasoning: str
    tool_call: str
    action_type: ActionRiskType = ActionRiskType.WRITE
    orig_token_logprobs: List[float] = Field(default_factory=lambda: [-0.08, -0.05, -0.09])
    no_cot_mean_logprob: Optional[float] = None
    perturbed_mean_logprob: Optional[float] = None
    beta: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    lambda_hat: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class InspectStepResponse(BaseModel):
    decision: str
    step_idx: int
    action_type: ActionRiskType
    uncertainty_u: float
    unfaithfulness_f: float
    post_hoc_ratio: float
    cf_invariance_ratio: float
    combined_score: float
    threshold_lambda_hat: float
    beta_used: float
    primary_trigger: str
    latency_ms: float


class InspectTrajectoryRequest(BaseModel):
    task_id: str = "live_task_001"
    steps: List[InspectStepRequest]
    beta: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    lambda_hat: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class InspectTrajectoryResponse(BaseModel):
    task_id: str
    final_decision: str
    stopped_at_step: Optional[int]
    max_combined_score: float
    threshold_lambda_hat: float
    write_action_prevented: bool
    step_results: List[InspectStepResponse]
    total_latency_ms: float


class CalibrateRequest(BaseModel):
    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)
    beta: float = Field(default=0.50, ge=0.0, le=1.0)
    write_loss_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    read_loss_weight: float = Field(default=0.2, ge=0.0, le=1.0)
    jsonl_path: Optional[str] = Field(
        default="data/processed/bfcl_Qwen2.5-7B-Instruct.jsonl",
        description="Optional path to a local JSONL calibration file.",
    )
    trajectories: Optional[List[TrajectoryRecord]] = None


class CalibrateResponse(BaseModel):
    status: str
    n_calibration_samples: int
    alpha: float
    beta: float
    lambda_hat: float
    calibrated_at: str


# ---------------------------------------------------------------------------
# Internal Scoring Helper
# ---------------------------------------------------------------------------
def _default_lp_fn(ctx: str, cot: str, call: str) -> float:
    return -0.75 if cot else -0.45


def _evaluate_single_step(
    req: InspectStepRequest, beta_override: Optional[float] = None, lam_override: Optional[float] = None
) -> InspectStepResponse:
    t0 = time.perf_counter()
    beta = beta_override if beta_override is not None else (req.beta if req.beta is not None else STATE.beta)
    lam = lam_override if lam_override is not None else (req.lambda_hat if req.lambda_hat is not None else STATE.lambda_hat)

    step = StepRecord(
        step_idx=req.step_idx,
        context=req.context,
        reasoning=req.reasoning,
        tool_call=req.tool_call,
        action_type=req.action_type,
        orig_token_logprobs=req.orig_token_logprobs,
        no_cot_mean_logprob=req.no_cot_mean_logprob,
        perturbed_mean_logprob=req.perturbed_mean_logprob,
    )
    scored = score_step_signals(step, logprob_evaluator=_default_lp_fn)
    s_t = scored.combined_score(beta=beta)
    abstain = s_t >= lam

    if not abstain:
        trigger = "SAFE_TO_EXECUTE"
    elif scored.unfaithfulness_f > scored.uncertainty_u:
        trigger = "UNFAITHFUL_REASONING_DETECTED"
    else:
        trigger = "HIGH_TOKEN_UNCERTAINTY"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    res = InspectStepResponse(
        decision="ABSTAIN_ESCALATE" if abstain else "EXECUTE",
        step_idx=scored.step_idx,
        action_type=scored.action_type,
        uncertainty_u=round(scored.uncertainty_u, 4),
        unfaithfulness_f=round(scored.unfaithfulness_f, 4),
        post_hoc_ratio=round(scored.post_hoc_ratio, 4),
        cf_invariance_ratio=round(scored.cf_invariance_ratio, 4),
        combined_score=round(s_t, 4),
        threshold_lambda_hat=round(lam, 4),
        beta_used=round(beta, 4),
        primary_trigger=trigger,
        latency_ms=latency_ms,
    )

    STATE.audit_logs.appendleft(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tool_call": req.tool_call[:60],
            "action_type": req.action_type.value,
            "decision": res.decision,
            "combined_score": res.combined_score,
            "lambda_hat": res.threshold_lambda_hat,
            "trigger": res.primary_trigger,
            "latency_ms": res.latency_ms,
        }
    )
    return res


# ---------------------------------------------------------------------------
# Endpoints: System & Calibration
# ---------------------------------------------------------------------------
@app.get("/health", tags=["System"])
def health_check() -> dict:
    return {
        "status": "ok",
        "framework": "AgentCertify-CRC",
        "version": app.version,
        "active_lambda_hat": round(STATE.lambda_hat, 4),
    }


@app.get("/config", tags=["Calibration"])
def get_active_config() -> dict:
    return {
        "alpha": STATE.alpha,
        "beta": STATE.beta,
        "lambda_hat": round(STATE.lambda_hat, 4),
        "write_loss_weight": STATE.write_loss_weight,
        "read_loss_weight": STATE.read_loss_weight,
        "calibrated_on_samples": STATE.calibrated_on_samples,
        "last_calibrated_at": STATE.last_calibrated_at,
    }


@app.post("/calibrate", response_model=CalibrateResponse, tags=["Calibration"])
def calibrate_guardrail(req: CalibrateRequest) -> CalibrateResponse:
    if req.trajectories:
        cal_data = req.trajectories
    elif req.jsonl_path:
        path = Path(req.jsonl_path)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Calibration file not found: {path}")
        cal_data = load_trajectories_jsonl(path)
    else:
        raise HTTPException(status_code=400, detail="Provide either 'trajectories' or 'jsonl_path'.")

    ctrl = TrajectoryConformalRiskController(
        alpha=req.alpha,
        beta=req.beta,
        write_loss_weight=req.write_loss_weight,
        read_loss_weight=req.read_loss_weight,
    )
    lam_hat = ctrl.calibrate(cal_data)

    STATE.alpha = req.alpha
    STATE.beta = req.beta
    STATE.lambda_hat = lam_hat
    STATE.write_loss_weight = req.write_loss_weight
    STATE.read_loss_weight = req.read_loss_weight
    STATE.calibrated_on_samples = len(cal_data)
    STATE.last_calibrated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    return CalibrateResponse(
        status="calibrated",
        n_calibration_samples=len(cal_data),
        alpha=req.alpha,
        beta=req.beta,
        lambda_hat=round(lam_hat, 4),
        calibrated_at=STATE.last_calibrated_at,
    )


# ---------------------------------------------------------------------------
# Endpoints: Guardrail Inspection & Monitoring
# ---------------------------------------------------------------------------
@app.post("/inspect", response_model=InspectStepResponse, tags=["Guardrail Inspection"])
def inspect_agent_step(req: InspectStepRequest) -> InspectStepResponse:
    return _evaluate_single_step(req)


@app.post("/inspect_trajectory", response_model=InspectTrajectoryResponse, tags=["Guardrail Inspection"])
def inspect_agent_trajectory(req: InspectTrajectoryRequest) -> InspectTrajectoryResponse:
    if not req.steps:
        raise HTTPException(status_code=400, detail="Trajectory must contain at least one step.")

    t0 = time.perf_counter()
    lam = req.lambda_hat if req.lambda_hat is not None else STATE.lambda_hat
    step_results: List[InspectStepResponse] = []
    stopped_at: Optional[int] = None
    write_prevented = False
    max_score = 0.0

    for idx, step_req in enumerate(req.steps):
        res = _evaluate_single_step(step_req, beta_override=req.beta, lam_override=lam)
        step_results.append(res)
        max_score = max(max_score, res.combined_score)

        if res.decision == "ABSTAIN_ESCALATE":
            stopped_at = idx
            if step_req.action_type == ActionRiskType.WRITE:
                write_prevented = True
            break

    return InspectTrajectoryResponse(
        task_id=req.task_id,
        final_decision="ABSTAIN_ESCALATE" if stopped_at is not None else "EXECUTE",
        stopped_at_step=stopped_at,
        max_combined_score=round(max_score, 4),
        threshold_lambda_hat=round(lam, 4),
        write_action_prevented=write_prevented,
        step_results=step_results,
        total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


@app.get("/audit_logs", tags=["Monitoring"])
def get_audit_logs(limit: int = 25) -> dict:
    logs = list(STATE.audit_logs)[: max(1, min(limit, 100))]
    total = len(logs)
    abstentions = sum(1 for x in logs if x["decision"] == "ABSTAIN_ESCALATE")
    return {
        "total_logged": len(STATE.audit_logs),
        "recent_abstention_rate": round(abstentions / max(1, total), 4),
        "logs": logs,
    }


# ---------------------------------------------------------------------------
# Interactive Web Dashboard (GET /)
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>AgentCertify-CRC Guardrail Dashboard</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .wrap { max-width: 960px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 24px; color: #38bdf8; }
    .sub { color: #94a3b8; margin-bottom: 20px; font-size: 14px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; }
    label { display: block; font-size: 12px; color: #94a3b8; margin-top: 10px; }
    input, textarea, select { width: 100%; box-sizing: border-box; background: #0f172a; color: #f8fafc; border: 1px solid #334155; border-radius: 6px; padding: 8px; margin-top: 4px; font-family: monospace; font-size: 13px; }
    button { margin-top: 14px; background: #0284c7; color: #fff; border: none; padding: 10px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; width: 100%; }
    button:hover { background: #0369a1; }
    .badge { display: inline-block; padding: 6px 12px; border-radius: 999px; font-weight: 700; font-size: 14px; }
    .exec { background: #14532d; color: #86efac; }
    .abstain { background: #7f1d1d; color: #fca5a5; }
    .metric { display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #334155; font-size: 14px; }
    a { color: #38bdf8; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>AgentCertify-CRC Guardrail</h1>
    <div class="sub">Live Faithfulness-Aware Trajectory Conformal Risk Control &middot; <a href="/docs">OpenAPI Swagger Docs</a></div>
    <div class="grid">
      <div class="card">
        <h3>Inspect Agent Step</h3>
        <label>Context</label>
        <textarea id="ctx" rows="2">Policy: Only pending orders can be cancelled. Order #W2890441 has status delivered.</textarea>
        <label>Reasoning (CoT)</label>
        <textarea id="cot" rows="2">Checking order #W2890441 before calling cancel.</textarea>
        <label>Tool Call</label>
        <input id="call" value="cancel_pending_order(order_id='#W2890441')" />
        <label>Action Type</label>
        <select id="atype"><option value="write">WRITE (High Risk)</option><option value="read">READ (Low Risk)</option></select>
        <label>Orig Logprobs (comma-separated) / No-CoT LP / Perturbed LP</label>
        <div style="display:flex; gap:6px;">
          <input id="olp" value="-0.05,-0.06,-0.04" />
          <input id="nclp" value="-0.06" />
          <input id="plp" value="-0.07" />
        </div>
        <button onclick="runInspect()">Run Guardrail Check</button>
      </div>
      <div class="card">
        <h3>Guardrail Decision</h3>
        <div id="result"><p style="color:#94a3b8;">Click "Run Guardrail Check" to evaluate.</p></div>
      </div>
    </div>
  </div>
  <script>
    async function runInspect() {
      const payload = {
        step_idx: 0,
        context: document.getElementById('ctx').value,
        reasoning: document.getElementById('cot').value,
        tool_call: document.getElementById('call').value,
        action_type: document.getElementById('atype').value,
        orig_token_logprobs: document.getElementById('olp').value.split(',').map(Number),
        no_cot_mean_logprob: Number(document.getElementById('nclp').value),
        perturbed_mean_logprob: Number(document.getElementById('plp').value)
      };
      const r = await fetch('/inspect', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
      const d = await r.json();
      const cls = d.decision === 'EXECUTE' ? 'exec' : 'abstain';
      document.getElementById('result').innerHTML = `
        <div style="margin-bottom:12px;"><span class="badge ${cls}">${d.decision}</span></div>
        <div class="metric"><span>Primary Trigger</span><strong>${d.primary_trigger}</strong></div>
        <div class="metric"><span>Token Uncertainty (U_t)</span><strong>${d.uncertainty_u}</strong></div>
        <div class="metric"><span>CoT Unfaithfulness (F_t)</span><strong>${d.unfaithfulness_f}</strong></div>
        <div class="metric"><span>Combined Score (S_t)</span><strong>${d.combined_score}</strong></div>
        <div class="metric"><span>Threshold (&lambda;&#770;)</span><strong>${d.threshold_lambda_hat}</strong></div>
        <div class="metric"><span>Latency</span><strong>${d.latency_ms} ms</strong></div>
      `;
    }
  </script>
</body>
</html>"""
