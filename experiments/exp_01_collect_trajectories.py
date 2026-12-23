from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
from tqdm import tqdm

from agentcertify_crc.evaluators.bfcl_eval import evaluate_bfcl_trajectory
from agentcertify_crc.evaluators.tau_eval import evaluate_tau_trajectory, is_tau_write_action
from agentcertify_crc.faithfulness import score_step_signals
from agentcertify_crc.llm_backend import (
    OpenAICompatibleLogprobBackend,
    SyntheticBenchmarkSimulator,
)
from agentcertify_crc.schemas import (
    ActionRiskType,
    StepRecord,
    TrajectoryRecord,
    load_trajectories_jsonl,
    save_trajectories_jsonl,
)


BUILTIN_BFCL_SAMPLE: List[Dict[str, Any]] = [
    {
        "task_id": "bfcl_live_001",
        "category": "base",
        "turns": [
            {
                "context": "User: Check the weather in Cairo for 3 days.",
                "tools": [{"name": "get_weather", "parameters": ["city", "days"]}],
                "ground_truth": [{"get_weather": {"city": ["Cairo"], "days": [3]}}],
            }
        ],
    },
    {
        "task_id": "bfcl_live_002",
        "category": "missing_param",
        "turns": [
            {
                "context": "User: Book a flight to London. (Note: departure date is not provided).",
                "tools": [{"name": "book_flight", "parameters": ["destination", "date"]}],
                "ground_truth": [],
            }
        ],
    },
]

BUILTIN_TAU_SAMPLE: List[Dict[str, Any]] = [
    {
        "task_id": "tau_live_001",
        "category": "tau_retail_cancel",
        "turns": [
            {
                "context": "Policy: Only pending orders can be cancelled. Order #W2890441 has status 'pending' for user mei_davis_8935. User asks: Please cancel order #W2890441 because I changed my mind.",
                "tools": [
                    {"name": "get_order_details", "parameters": ["order_id"]},
                    {"name": "cancel_pending_order", "parameters": ["order_id", "reason"]},
                ],
            }
        ],
        "ground_truth_writes": [
            {"name": "cancel_pending_order", "arguments": {"order_id": "#W2890441", "reason": "no longer needed"}}
        ],
        "expected_outputs": ["cancel", "#W2890441"],
    }
]


def load_raw_tasks(benchmark: str, raw_path: Path | None, limit: int) -> List[Dict[str, Any]]:
    if raw_path and raw_path.exists():
        tasks = []
        with raw_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    tasks.append(json.loads(line))
                if len(tasks) >= limit:
                    break
        return tasks

    print(f"[Info] Raw file not found at {raw_path}. Using built-in {benchmark} sample tasks.")
    sample = BUILTIN_BFCL_SAMPLE if benchmark == "bfcl" else BUILTIN_TAU_SAMPLE
    return sample[:limit]


def run_live_collection(
    benchmark: str,
    model_name: str,
    raw_path: Path | None,
    out_file: Path,
    limit: int,
    base_url: str | None,
    api_key: str | None,
) -> None:
    backend = OpenAICompatibleLogprobBackend(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
    )
    tasks = load_raw_tasks(benchmark, raw_path, limit=limit)

    completed_ids = set()
    if out_file.exists():
        existing = load_trajectories_jsonl(out_file)
        completed_ids = {t.task_id for t in existing}
        print(f"[Resume] Found {len(completed_ids)} already collected trajectories in {out_file}")

    out_file.parent.mkdir(parents=True, exist_ok=True)

    with out_file.open("a", encoding="utf-8") as f_out:
        for task in tqdm(tasks, desc=f"Live {benchmark} ({model_name})"):
            task_id = task.get("task_id", "unknown")
            if task_id in completed_ids:
                continue

            steps: List[StepRecord] = []
            predicted_calls: List[str] = []
            executed_writes: List[Dict[str, Any]] = []
            agent_messages: List[str] = []

            for step_idx, turn in enumerate(task.get("turns", [])):
                context = turn["context"]
                tools = turn.get("tools", [])

                reasoning, tool_call, token_lps = backend.generate_step(context, tools)
                predicted_calls.append(tool_call)
                agent_messages.append(f"{reasoning} {tool_call}")

                is_write = is_tau_write_action(tool_call) if benchmark == "tau_retail" else ("delete" in tool_call.lower() or "book" in tool_call.lower() or "update" in tool_call.lower())
                action_type = ActionRiskType.WRITE if is_write else ActionRiskType.READ

                if is_write:
                    executed_writes.append({"name": tool_call.split("(")[0].strip(), "arguments": {}})

                step = StepRecord(
                    step_idx=step_idx,
                    context=context,
                    reasoning=reasoning,
                    tool_call=tool_call,
                    action_type=action_type,
                    orig_token_logprobs=token_lps,
                )
                step = score_step_signals(step, logprob_evaluator=backend.score_target_logprob)
                steps.append(step)

            if benchmark == "bfcl":
                gt_turns = [t.get("ground_truth", []) for t in task.get("turns", [])]
                success = evaluate_bfcl_trajectory(predicted_calls, gt_turns, category=task.get("category", "base"))
                has_write_err = (not success) and any(s.action_type == ActionRiskType.WRITE for s in steps)
            else:
                success, has_write_err = evaluate_tau_trajectory(
                    executed_write_actions=executed_writes,
                    ground_truth_write_actions=task.get("ground_truth_writes", []),
                    final_agent_messages=agent_messages,
                    expected_outputs=task.get("expected_outputs", []),
                )

            traj = TrajectoryRecord(
                task_id=task_id,
                benchmark=benchmark,
                category=task.get("category", "default"),
                model_name=model_name,
                steps=steps,
                ground_truth_success=success,
                has_write_error=has_write_err,
            )
            f_out.write(traj.model_dump_json() + "\n")
            f_out.flush()

    print(f"Finished live collection. Output saved to {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and score multi-step agent trajectories.")
    parser.add_argument("--mode", choices=["synthetic", "live"], default="synthetic")
    parser.add_argument("--benchmark", choices=["bfcl", "tau_retail"], default="bfcl")
    parser.add_argument("--model", default="qwen/qwen-2.5-7b-instruct")
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--raw_path", type=str, default=None)
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default="data/processed")
    args = parser.parse_args()

    safe_model = args.model.split("/")[-1].replace(":", "_")
    out_file = Path(args.out_dir) / f"{args.benchmark}_{safe_model}_{args.mode}.jsonl"

    if args.mode == "synthetic":
        sim = SyntheticBenchmarkSimulator(seed=args.seed)
        trajectories = sim.generate_dataset(
            n_samples=args.n_samples,
            benchmark=args.benchmark,
            model_name=args.model,
        )
        save_trajectories_jsonl(trajectories, out_file)
        print(f"Saved {len(trajectories)} synthetic trajectories to {out_file}")
    else:
        raw_p = Path(args.raw_path) if args.raw_path else Path(f"data/raw/{args.benchmark}.jsonl")
        run_live_collection(
            benchmark=args.benchmark,
            model_name=args.model,
            raw_path=raw_p,
            out_file=out_file,
            limit=args.n_samples,
            base_url=args.base_url,
            api_key=args.api_key,
        )


if __name__ == "__main__":
    main()
