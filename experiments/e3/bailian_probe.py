"""Small native-Codex capacity probe using the existing resident MCP workers."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from experiments.e3.capture_model import write
from experiments.e3.manifest import digest

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/e3-bailian-hard-probe-20261108"
TASK_IDS = ("filesystem-005", "filesystem-002", "retail-104", "retail-30")
MODELS = {
    "qwen3.5-27b": (27, 27),
    "qwen3.5-35b-a3b": (35, 3),
    "qwen3.8-27b": (27, 27),
    "qwen3.5-122b-a10b": (122, 10),
    "qwen3.5-397b-a17b": (397, 17),
}


def bailian_request(payload: dict) -> None:
    """Use Bailian's thinking switch and losslessly flatten text-only tool outputs."""
    payload.pop("reasoning", None)
    for item in payload.get("input", []):
        if item.get("type") != "function_call_output" or not isinstance(item.get("output"), list):
            continue
        blocks = item["output"]
        if not all(block.get("type") == "input_text" and isinstance(block.get("text"), str) for block in blocks):
            raise ValueError("This probe only supports text tool outputs")
        item["output"] = "\n".join(block["text"] for block in blocks)


def select_tasks(tasks: list[dict]) -> list[dict]:
    """Keep hard cases fixed before observing any candidate model result."""
    lookup = {task["id"]: task for task in tasks}
    selected = [lookup[identity] for identity in TASK_IDS]
    assert all(t["workload"] == "Filesystem" for t in selected[:2])
    assert all(t["workload"] == "Retail" for t in selected[2:])
    return selected


def success(row: dict, task: dict, dialogue: list[dict]) -> dict:
    """Require execution, exact business state, and required customer-facing facts."""
    facts = task.get("official_task", {}).get("evaluation_criteria", {}).get("communicate_info", [])
    messages = [m["content"].casefold().replace(",", "") for m in dialogue if m["role"] == "user"]
    communicated = all(any(str(fact).casefold() in message for message in messages) for fact in facts)
    stopped = task["workload"] != "Retail" or row["validation"].get("user_stopped", False)
    return {"success": bool(row["validation"]["ok"] and not row["error"] and row["D_complete"]
                            and row["tool_calls"] and stopped and communicated),
            "required_info_communicated": communicated, "customer_stopped": stopped}


def prepare() -> None:
    """Seal the selected cases, model ladder and bounded exploratory protocol."""
    if (OUTPUT / "plan.json").exists():
        raise FileExistsError("Keep the existing probe plan")
    parent_path = ROOT / "results/e3-codex-gpt-oss-142-fixed-run-20261108/plan.json"
    parent = json.loads(parent_path.read_text())
    assert digest(parent_path) == json.loads(parent_path.with_name("seal.json").read_text())["plan_sha256"]
    config_path = ROOT / "experiments/e3/config/bailian_qwen3_5_397b_a17b.json"
    config = json.loads(config_path.read_text())["model"]
    files = {**parent["files"], str(Path(__file__).resolve()): digest(Path(__file__)),
             str(config_path): digest(config_path)}
    for name, expected in files.items():
        assert digest(Path(name)) == expected, name
    plan = {"tasks": select_tasks(parent["tasks"]), "preflight": [], "models": MODELS,
            "api_base_url": config["base_url"], "api_key_env": config["api_key_env"],
            "model_settings": {"enable_thinking": True,
                "max_output_tokens": 8192, "parallel_tool_calls": False, "temperature": 0, "top_p": 1, "store": False},
            "retail_user_model": parent["retail_user_model"], "files": files,
            "parent_plan_sha256": digest(parent_path),
            "selection": {"pool": "Existing corrected Filesystem71 and Retail71, not the entire upstream benchmarks",
                "filesystem-005": "Standard 30-character substring matching with exact 1-indexed offsets; all 20 files must be classified; no Python permitted.",
                "filesystem-002": "Duplicate classification across all original files and moving every duplicate while preserving unique files.",
                "retail-104": "Maximum five official DB mutations, across multiple orders and address/item changes; tracking number must be communicated.",
                "retail-30": "Tied maximum 13 reference actions, identity lookup, exchange-or-return branch, dependent cancellation, and another return."},
            "protocol": "Native Codex CLI, only benchmark MCP tools, fresh process/session per attempt; same tasks, user simulator and settings for all candidates; no validator feedback.",
            "budget": "At most 28 business attempts: four fixed cases per candidate screen, then up to two independent repeat rounds for the smallest passing candidate. No score-driven repair within an attempt.",
            "stability": "Exploratory criterion: all four cases pass three fresh attempts each. This is not a statistical guarantee or a full-workload success rate.",
            "grading": "Filesystem contract-v2 with input integrity. Retail strict full DB equality plus required-information substring checks and customer termination; not a full policy audit.",
            "codex_version": subprocess.check_output(["codex", "--version"], text=True).strip()}
    write(OUTPUT / "plan.json", plan)
    write(OUTPUT / "seal.json", {"plan_sha256": digest(OUTPUT / "plan.json")})
    print(json.dumps({"tasks": TASK_IDS, "models": list(MODELS), "output": str(OUTPUT)}))


async def native_codex(folder: Path, identity: str, definitions: list[dict], prompt: str,
                       system: str, tools: Any, endpoint: str, plan: dict) -> dict:
    """Point the unchanged native Codex loop at the configured Bailian endpoint."""
    from experiments.e3.codex_capture import run
    from experiments.e3.omp_api_timing import TimingProxy

    api = folder / "api"
    api.mkdir()
    proxy = TimingProxy(api, plan["api_base_url"], plan["model"], api_path="responses",
                        request_overrides=plan["model_settings"], flat_tool_namespaces=True,
                        request_transform=bailian_request)
    prefix = "model_providers.bailian."
    overrides = {"model_provider": '"bailian"', prefix + "name": '"Alibaba Bailian"',
        prefix + "base_url": json.dumps(proxy.base_url), prefix + "env_key": json.dumps(plan["api_key_env"]),
        prefix + "wire_api": '"responses"', prefix + "requires_openai_auth": "false",
        prefix + "supports_websockets": "false", prefix + "request_max_retries": "0",
        prefix + "stream_max_retries": "0", "model_reasoning_effort": '"high"',
        "model_context_window": "131072", "model_auto_compact_token_limit": "110000"}
    config = {"model": {"name": plan["model"], "codex_overrides": overrides},
              "tool": {"endpoint": endpoint}, "session_timeout_s": 600}
    manifest = folder / "public-task.json"
    write(manifest, {"tasks": [{"task_id": identity, "prompt": prompt, "tool_definitions": definitions}]})
    workload = next(t["workload"] for t in plan["tasks"] if t["id"] == identity)
    resume, clean = None, False
    try:
        for number in range(10):
            directory = folder / "codex/rounds" / f"{number:02d}"
            result = await run(identity, config, directory, manifest=manifest, workload=workload,
                uid=identity, resume_id=resume, prompt=system + "\n\n" + prompt if number == 0 else prompt)
            resume = result["request_id"]
            answer = (directory / "answer.txt").read_text() if (directory / "answer.txt").exists() else ""
            (folder / "answer.txt").write_text(answer)
            if result["task_status"] != "agent_completed":
                raise RuntimeError("Native Codex failed: " + str(result.get("error")))
            if tools.user_model is None or tools.user_stopped:
                break
            reply = await tools.speak(answer)
            if tools.user_stopped:
                break
            prompt = reply["message"]
        else:
            raise RuntimeError("Customer dialogue turn budget exhausted")
        clean = True
        return {"text": answer}
    finally:
        write(folder / "dialogue.json", {"messages": tools.user_messages if tools.user_model else []})
        expected = sum(c.get("response_metadata", {}).get("status") == "completed" for c in proxy.calls)
        await asyncio.to_thread(proxy.finish, clean, expected)


async def worker(cell: Path, identity: str) -> None:
    """Reuse resident MCP setup and retain additional customer-information checks."""
    from experiments.e3 import codex_gpt_oss as capture

    capture.OUTPUT = cell
    plan = capture.load_plan(identity)
    capture.MODEL = plan["model"]
    capture.native_codex = native_codex
    await capture.worker(identity, "formal")
    folder = cell / "formal" / identity
    row = json.loads((folder / "result.json").read_text())
    task = next(t for t in plan["tasks"] if t["id"] == identity)
    dialogue_path = folder / "dialogue.json"
    dialogue = json.loads(dialogue_path.read_text())["messages"] if dialogue_path.exists() else []
    checked = {**row, **success(row, task, dialogue)}
    write(folder / "probe-result.json", checked)
    print(json.dumps(checked), flush=True)


async def run_stage(model: str, repeat: int, selected: list[str] | tuple[str, ...]) -> None:
    """Run one predeclared model/repeat without replacing an existing attempt."""
    assert model in MODELS and repeat in range(3)
    assert digest(OUTPUT / "plan.json") == json.loads((OUTPUT / "seal.json").read_text())["plan_sha256"]
    plan = json.loads((OUTPUT / "plan.json").read_text())
    cell = OUTPUT / model / f"repeat-{repeat}"
    if not cell.exists():
        cell.mkdir(parents=True)
        write(cell / "plan.json", {**plan, "model": model, "repeat": repeat,
                                  "probe_plan_sha256": digest(OUTPUT / "plan.json")})
        write(cell / "seal.json", {"plan_sha256": digest(cell / "plan.json")})
    for identity in selected:
        folder = cell / "formal" / identity
        if (folder / "probe-result.json").exists():
            continue
        if (folder / "started.json").exists():
            raise RuntimeError("Preserve interrupted attempt: " + str(folder))
        attempts = len(list(OUTPUT.glob("*/repeat-*/formal/*/started.json")))
        if attempts >= 28:
            raise RuntimeError("Probe budget exhausted")
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "worker.log").open("w") as log:
            process = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.bailian_probe",
                "worker", "--cell", str(cell), "--task", identity, cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "ATSUITE_SESSION_ROOT": str(folder / "session"),
                     "CODEX_HOME": str(folder / "codex-home"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
            await process.wait()
        if process.returncode or not (folder / "probe-result.json").exists():
            raise RuntimeError("Worker failed before final receipt: " + str(folder))
        row = json.loads((folder / "probe-result.json").read_text())
        print(json.dumps({"model": model, "repeat": repeat, "task": identity, "success": row["success"],
                          "error": row["error"], "api_calls": row["api_calls"]}), flush=True)
        if row["error"]:
            raise RuntimeError("Inspect runtime/API failure before continuing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "worker"])
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--task", choices=list(TASK_IDS))
    parser.add_argument("--cell", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "worker":
        asyncio.run(worker(args.cell, args.task))
    else:
        asyncio.run(run_stage(args.model, args.repeat, [args.task] if args.task else TASK_IDS))
