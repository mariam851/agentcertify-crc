# AgentCertify-CRC: Faithfulness-Aware Trajectory Conformal Risk Control for Reliable Tool-Using LLM Agents

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Tests-5%20Passed-brightgreen.svg)](#2-running-tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AgentCertify-CRC** is a lightweight, single-pass runtime guardrail and calibration framework for tool-using Large Language Model (LLM) agents. It couples **Chain-of-Thought (CoT) Faithfulness Auditing** with **Cost-Sensitive Trajectory-Level Conformal Risk Control (CRC)** to provide distribution-free, finite-sample execution risk guarantees ($\mathbb{E}[L_{n+1}(\hat{\lambda})] \le \alpha$)—stopping silent hallucinations and irreversible `WRITE`-API failures before execution.

---

## Why Use AgentCertify-CRC?

Tool-using agents routinely fail in production for three reasons that standard guardrails miss:

1. **High-Confidence Hallucinations (Logit Overconfidence):** LLMs often violate system policies or call irrelevant tools with near-zero token uncertainty ($U_t \approx 0.05$). Uncertainty-only guardrails (such as raw token NLL or MCQA-based conformal planners) pass these actions straight through.
2. **Irreversible Side Effects & Cascading Errors:** Calling a `WRITE` API (e.g., cancelling an order, booking a flight, mutating a database) cannot be undone, and calibrating steps independently breaks trajectory-level guarantees as errors compound over multiple turns.
3. **Prohibitive Sampling Overhead:** Existing conformal language modeling approaches rely on repeated sampling ($k_{\max}=20$ trajectories), which is too slow and unsafe for live tool-calling agents.

| Capability | Vanilla Agent | Uncalibrated NLL | Naive Step-Level CP | Uncertainty-Only CRC ($\beta=0$) | **AgentCertify-CRC (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Finite-sample trajectory risk guarantee ($\le \alpha$) | No | No | No (cascading violation) | Yes | **Yes** |
| Catches high-confidence unfaithful CoT hallucinations | No | No | Partial | No | **Yes** |
| Asymmetric `WRITE` vs. `READ` failure cost | No | No | No | Yes | **Yes** |
| Single-pass runtime auditing (no $k=20$ sampling) | N/A | Yes | Yes | Yes | **Yes** |
| Sub-millisecond guardrail decision latency | N/A | Yes | Yes | Yes | **Yes (< 0.3 ms)** |

---

## Live Runtime Guardrail Demo

AgentCertify-CRC ships with a FastAPI service and an interactive inspection dashboard. Every tool call is audited against the calibrated threshold $\hat{\lambda}$ and tagged with an interpretable trigger (`SAFE_TO_EXECUTE`, `UNFAITHFUL_REASONING_DETECTED`, or `HIGH_TOKEN_UNCERTAINTY`).

### 1. Blocking a High-Confidence Policy Violation (`UNFAITHFUL_REASONING_DETECTED`)
The agent attempts to cancel an already-delivered order with very low token uncertainty ($U_t = 0.0488$). Because perturbing context evidence barely changes the tool call probability ($F_t = 0.9851$), the combined score ($S_t = 0.5169 > \hat{\lambda}$) triggers an immediate block and human escalation.

<p align="center">
  <img src="assets/screenshots/api_2.png" alt="Blocking unfaithful high-confidence write action" width="850"/>
</p>

### 2. Approving a Grounded Read Action (`SAFE_TO_EXECUTE`)
When the agent checks order details first in compliance with policy—exhibiting both low uncertainty ($U_t = 0.0198$) and strong causal reliance on context evidence ($F_t = 0.1691$)—the guardrail approves execution ($S_t = 0.0945 \le \hat{\lambda}$) in `0.053 ms`.

<p align="center">
  <img src="assets/screenshots/api_3.png" alt="Approving safe and faithful read action" width="850"/>
</p>

### 3. Catching Irrelevant Tool Calls (`HIGH_TOKEN_UNCERTAINTY`)
When asked to book a flight while only weather tools are available, high token uncertainty ($U_t = 0.6412$) pushes $S_t = 0.5036$ above the live calibrated threshold ($\hat{\lambda} = 0.3537$), halting the `WRITE` call in `0.033 ms`.

<p align="center">
  <img src="assets/screenshots/api_1.png" alt="Blocking uncertain irrelevant tool call" width="850"/>
</p>

---

## How It Works

At each step $t$ of an agent trajectory $\tau = (s_1, r_1, a_1, \dots, s_T, r_T, a_T)$, AgentCertify-CRC computes two bounded signals in $[0, 1]$ via single-pass log-probability scoring over the generated tool call tokens $a_t$:

1. **Length-Normalized Token Uncertainty ($U_t$):**
   $$U_t = 1 - \exp\!\left(\frac{1}{\vert{}a_t\vert{}}\sum_{j \in a_t}\log p_\theta(\sigma_j \mid s_t, r_t, \sigma_{<j})\right)$$

2. **CoT Unfaithfulness Score ($F_t$):**
   Combines two causal diagnostic ratios clipped to $[0, 1]$:
   - **Early Answering / Post-Hoc Ratio ($F_t^{\text{post}}$):** $p_\theta(a_t \mid s_t, \emptyset) / (p_\theta(a_t \mid s_t, r_t) + \epsilon)$, measuring whether the tool call was decided before reasoning.
   - **Counterfactual Evidence Invariance ($F_t^{\text{cf}}$):** $p_\theta(a_t \mid s_t^{\text{pert}}, r_t^{\text{pert}}) / (p_\theta(a_t \mid s_t, r_t) + \epsilon)$, measuring whether masking entities referenced in the CoT causes the tool probability to collapse.

3. **Causal Trajectory Risk Control ($\hat{\lambda}$):**
   Steps are aggregated monotonically via $S(\tau_{1:t}) = \max_{1 \le k \le t}\big[(1-\beta)U_k + \beta F_k\big]$. Given a calibration set of $n$ trajectories and bounded failure cost $L_i(\lambda) \in [0, B]$ (assigning full weight $1.0$ to irreversible `WRITE` errors and $0.2$ to `READ` errors), the guardrail calibrates the largest permissible threshold $\hat{\lambda}$ satisfying the Conformal Risk Control bound:
   $$\frac{n}{n+1}\hat{R}_n(\lambda) + \frac{B}{n+1} \le \alpha \implies \mathbb{E}\big[L_{n+1}(\hat{\lambda})\big] \le \alpha$$
   At runtime, the agent executes autonomously if $S(\tau_{1:t}) \le \hat{\lambda}$, and immediately abstains/escalates (`ABSTAIN_ESCALATE`) the moment $S(\tau_{1:t}) > \hat{\lambda}$.

---

## Empirical Highlights

### 1. Live `Qwen2.5-7B-Instruct` Evaluation on BFCL ($n=180$)
Evaluated on 180 real BFCL tasks (`60 simple`, `60 multiple`, `60 irrelevance`) in 4-bit NF4 on Tesla T4 across 100 random 40/60 calibration-test splits (binary task-failure loss $L_i \in \{0, 1\}$; model-initiated `ABSTAIN` bypasses execution auditing).

* **Executed Call Signal AUROC ($n=153$, 33 errors):** Counterfactual faithfulness $F_{\text{cf}}$ achieves **`0.608`** AUROC, outperforming token uncertainty $U_t$ (`0.547`) and improving monotonically with $\beta$.
* **Risk Control & Efficiency:** All CRC variants strictly satisfy $\text{Empirical Risk} \le \alpha$, while incorporating $F_{\text{cf}}$ reduces unnecessary guardrail abstentions and raises execution precision over uncertainty-only CRC:

| Target $\alpha$ | Method | Empirical Risk $\downarrow$ | Guardrail Abst. $\downarrow$ | Exec. Precision $\uparrow$ |
| :---: | :--- | :---: | :---: | :---: |
| `0.10` | Vanilla `Qwen2.5-7B` | 0.186 ± 0.023 | 0.000 | 0.782 |
| `0.10` | Uncertainty-Only CRC ($\beta=0$) | **0.096 ± 0.043** | 0.403 ± 0.096 | 0.796 |
| `0.10` | AgentCertify-CRC ($\beta=0.5, F_{\text{cf}}$) | **0.098 ± 0.041** | 0.354 ± 0.136 | 0.810 |
| `0.10` | Faithfulness-Only CRC ($\beta=1.0, F_{\text{cf}}$) | **0.087 ± 0.040** | **0.317 ± 0.101** | **0.843** |
| `0.15` | Uncertainty-Only CRC ($\beta=0$) | **0.142 ± 0.051** | 0.219 ± 0.146 | 0.782 |
| `0.15` | AgentCertify-CRC ($\beta=0.5, F_{\text{cf}}$) | **0.140 ± 0.051** | **0.166 ± 0.131** | 0.801 |
| `0.15` | Faithfulness-Only CRC ($\beta=1.0, F_{\text{cf}}$) | **0.128 ± 0.057** | 0.178 ± 0.116 | **0.818** |

<p align="center">
  <img src="results/figures/live_bfcl_eval.png" alt="Live Qwen2.5-7B-Instruct BFCL evaluation" width="900"/>
</p>

### 2. Multi-Step Cost-Sensitive Stress Test (800 Trajectories, 100 Splits)
Evaluates cascading trajectory risk under asymmetric `WRITE` (`1.0`) vs. `READ` (`0.2`) failure costs (avg. 3.43 steps/trajectory).

| Target $\alpha$ | Method | Empirical Risk $\downarrow$ | Abstention Rate $\downarrow$ | Auto. Precision $\uparrow$ | Write Error $\downarrow$ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0.05` | Vanilla Agent | 0.259 ± 0.013 | 0.000 | 0.618 | 0.228 |
| `0.05` | Naive Step-Level CP | 0.118 ± 0.018 | 0.201 | 0.774 | 0.102 |
| `0.05` | Uncertainty-Only CRC ($\beta=0$) | **0.047 ± 0.012** | 0.845 ± 0.038 | 0.538 | 0.041 |
| `0.05` | **AgentCertify-CRC ($\beta=0.5$)** | **0.047 ± 0.014** | **0.307 ± 0.022** | **0.891** | **0.040** |
| `0.10` | Naive Step-Level CP | 0.260 ± 0.012 | 0.000 | 0.616 | 0.229 |
| `0.10` | Uncertainty-Only CRC ($\beta=0$) | **0.096 ± 0.021** | 0.460 ± 0.156 | 0.715 | 0.083 |
| `0.10` | **AgentCertify-CRC ($\beta=0.5$)** | **0.095 ± 0.022** | **0.235 ± 0.025** | **0.806** | **0.082** |

<p align="center">
  <img src="results/figures/risk_coverage.png" alt="Risk-coverage trade-off across target risk levels" width="820"/>
</p>

---

## Quickstart & Usage

### 1. Installation

```bash
git clone https://github.com/mariam851/agentcertify-crc.git
cd agentcertify-crc
pip install -e .
```

### 2. Running Tests

```bash
pytest -q
```

### 3. Launch the Guardrail API & Dashboard

```bash
python -m uvicorn agentcertify_crc.api.app:app --reload --port 8000
```

- **Interactive Dashboard:** `[http://127.0.0.1:8000](http://127.0.0.1:8000)`
- **OpenAPI / Swagger Docs:** `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`

### 4. Calibrate on Real Trajectories (`POST /calibrate`)

**Bash / cURL:**
```bash
curl -X POST http://127.0.0.1:8000/calibrate \
  -H "Content-Type: application/json" \
  -d '{
    "alpha": 0.10,
    "beta": 0.50,
    "write_loss_weight": 1.0,
    "read_loss_weight": 1.0,
    "jsonl_path": "data/processed/bfcl_live_v2_Qwen2.5-7B-Instruct.jsonl"
  }'
```

**Windows PowerShell:**
```powershell
$cal = @{
    alpha = 0.10
    beta = 0.50
    write_loss_weight = 1.0
    read_loss_weight = 1.0
    jsonl_path = "data/processed/bfcl_live_v2_Qwen2.5-7B-Instruct.jsonl"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/calibrate" -Method Post -ContentType "application/json" -Body $cal
```

**Python API usage:**
```python
import random
from agentcertify_crc.conformal_crc import TrajectoryConformalRiskController
from agentcertify_crc.schemas import load_trajectories_jsonl

trajectories = load_trajectories_jsonl("data/processed/bfcl_live_v2_Qwen2.5-7B-Instruct.jsonl")
random.Random(42).shuffle(trajectories)
cal_set, test_set = trajectories[:72], trajectories[72:]

controller = TrajectoryConformalRiskController(
    alpha=0.10, beta=0.50, write_loss_weight=1.0, read_loss_weight=1.0
)
lambda_hat = controller.calibrate(cal_set)
metrics = controller.evaluate(test_set)
print(f"Calibrated lambda_hat={lambda_hat:.4f} | Test Risk={metrics.empirical_risk:.3f}")
```

### 5. Reproduce All Paper Tables & Figures

```bash
python experiments/exp_02_run_calibration_eval.py
python experiments/exp_03_ablation_and_drift.py
python experiments/exp_04_generate_paper_assets.py
python experiments/exp_05_live_bfcl_eval.py
python experiments/exp_06_plot_live_bfcl.py
```

---

## Repository Structure

```text
agentcertify-crc/
├── assets/screenshots/          # Live guardrail dashboard screenshots (api_1–api_3)
├── configs/                     # Experiment & risk configurations
├── data/processed/              # Live Qwen2.5-7B-Instruct BFCL trajectories (n=180)
├── experiments/                 # Reproducible evaluation, ablation & plotting scripts (exp_01–exp_06)
├── notebooks/                   # Diagnostic notebooks & Colab live inference notebook
├── results/
│   ├── figures/                 # 300-DPI paper figures (live BFCL, risk-coverage, scatter, cascade)
│   └── tables/                  # Auto-generated LaTeX tables (table1–table3)
├── src/agentcertify_crc/
│   ├── conformal_crc.py         # Cost-sensitive Trajectory Conformal Risk Control engine
│   ├── faithfulness.py          # Single-pass Early Answering & Counterfactual Masking auditor
│   ├── baselines.py             # Vanilla, Uncalibrated NLL, Naive Step-CP, Uncertainty-Only CRC
│   ├── schemas.py               # Pydantic schemas for trajectories, steps & metrics
│   └── api/                     # FastAPI guardrail service & live web dashboard
├── tests/                       # Unit tests for monotonicity, CRC finite-sample bounds & perturbations
├── pyproject.toml
└── LICENSE
```

---

## Citation

If you use **AgentCertify-CRC** in your research or production pipelines, please cite:

```bibtex
@article{ali2026agentcertifycrc,
  title   = {Faithfulness-Aware Trajectory Conformal Risk Control for Reliable Tool-Using LLM Agents},
  author  = {Mariam Zakaria Moussa Ali},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/mariam851/agentcertify-crc}
}
```

## License

Released under the [MIT License](LICENSE).
