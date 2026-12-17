"""Capture native Codex CLI events against each request's isolated MCP service."""

import asyncio
import json
import os
import shutil
import time
import uuid
from pathlib import Path


def prompt_for(task: dict, workload: str, uid: str) -> str:
    """Expose task inputs and output conventions, never sealed verification answers."""
    instructions = [
        "Complete this benchmark task using only the benchmark MCP tools. Do not use other tools.",
        f"Use uid={uid} in EVERY tool call. State persists in this MCP session; do not restore snapshots.",
        task["prompt"],
    ]
    if workload == "ClaudeCodeReview":
        instructions += [f"First select repository {task['project']} with repo_git_select_repository.",
                         'Return JSON: {"verdict":"approve|changes_requested","findings":[{"file":"...","line":1,"body":"..."}]}']
    elif workload == "ScientificComputation":
        instructions += ['Return JSON: {"solution_tensor":"stored name"}. Use summary_only=true for large operations.']
    elif workload == "TravelPlanner":
        instructions += [task.get("planner_instruction", ""),
                         'Return JSON: {"plan":[{"days":1,"current_city":"...","transportation":"...",'
                         '"breakfast":"...","attraction":"...","lunch":"...","dinner":"...","accommodation":"..."}]}']
    else:
        raise ValueError("Unsupported Codex workload: " + workload)
    return "\n\n".join(instructions)


def outcome(directory: Path) -> dict:
    """Keep recording completion separate from agent completion and business correctness."""
    result = json.loads((directory / "result.json").read_text())
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    turns = [e for e in events if e["type"] == "turn.completed"]
    threads = [e["thread_id"] for e in events if e["type"] == "thread.started"]
    calls = [e["item"] for e in events if e["type"] == "item.completed"
             and e.get("item", {}).get("type") == "mcp_tool_call"]
    complete = bool(turns) and result["exit_code"] == 0 and not result["timeout"]
    timing_path = directory / "llm-api-summary.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {"complete": False, "llm_api_total_s": None}
    failures = [e.get("error") or e.get("message") for e in events if e["type"] in {"turn.failed", "error"}]
    failures = [e.get("message") if isinstance(e, dict) else e for e in failures]
    return {"capture_status": "complete" if threads and result.get("ended_ns") else "incomplete",
            "task_status": "agent_completed" if complete else "failed",
            "business_success": None, "validation": {"status": "not_evaluated"},
            "failure_origin": None if complete else "timeout" if result["timeout"] else "codex",
            "request_id": threads[0] if threads else result["uid"], "trace": str(directory.resolve()),
            "tool_calls": len(calls), "usage": turns[-1].get("usage", {}) if turns else {},
            "successful_tool_calls": sum(c.get("status") == "completed" and not c.get("error") for c in calls),
            "model": result["model"], "error": result.get("error") or next((e for e in reversed(failures) if e), None),
            "llm_api_timing": timing}


async def run(task_id: str, config: dict, output: Path, *, manifest: Path, workload: str,
              resume_id: str | None = None, uid: str | None = None, prompt: str | None = None) -> dict:
    """Run once, retaining raw JSONL, receive timestamps, native rollout, and final answer."""
    output.mkdir(parents=True, exist_ok=False)
    task = next(t for t in json.loads(manifest.read_text())["tasks"] if t["task_id"] == task_id)
    uid = uid or uuid.uuid4().hex
    prompt = prompt if prompt is not None else prompt_for(task, workload, uid)
    (output / "prompt.txt").write_text(prompt)
    # An empty working directory keeps sealed benchmark answers out of Codex's context.
    working = output / "workspace"
    working.mkdir()
    from experiments.e3.codex_api_timing import TimingCollector
    timing = TimingCollector(output)
    command = ["codex", "exec", "--ignore-user-config", "--skip-git-repo-check", "--json",
               "-C", str(working), "-s", "read-only", "-m", config["model"]["name"],
               "-o", str(output / "answer.txt")]
    if resume_id:
        command = ["codex", "exec", "resume", "--ignore-user-config", "--skip-git-repo-check", "--json",
                   "-m", config["model"]["name"], "-o", str(output / "answer.txt"),
                   "-c", 'sandbox_mode="read-only"']
    overrides = {
        "approval_policy": '"never"', "model_reasoning_effort": '"low"',
        "features.shell_tool": "false", "features.apps": "false", "features.multi_agent": "false",
        "features.skip_host_skill_discovery": "true", "web_search": '"disabled"',
        "mcp_servers.benchmark.url": json.dumps(config["tool"]["endpoint"] + "/mcp"),
        "mcp_servers.benchmark.required": "true", "mcp_servers.benchmark.tool_timeout_sec": "240",
        "mcp_servers.benchmark.default_tools_approval_mode": '"approve"',
        "mcp_servers.benchmark.enabled_tools": json.dumps(
            [t["name"] for t in task["tool_definitions"]]
            + (["repo_git_select_repository"] if workload == "ClaudeCodeReview" else [])),
    }
    overrides.update(config["model"].get("codex_overrides", {}))
    overrides.update(timing.config())
    for key, value in overrides.items():
        command.extend(["-c", key + "=" + value])
    command.extend([resume_id, "-"] if resume_id else ["-"])
    metadata = {"uid": uid, "model": config["model"]["name"], "command": command,
                "started_ns": time.time_ns(), "timeout": False, "business_success": None,
                "limits": "Native Codex trace, not LangGraph Replay format. Business correctness not evaluated. "
                          "CLI receipt timestamps are not exact model inference durations. Seed is not supported by Codex."}
    thread_id = None
    with (output / "stderr.log").open("wb") as err, (output / "events.jsonl").open("wb") as raw, (output / "timed-events.jsonl").open("w") as timed:
        process = None
        try:
            process = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE, stderr=err, limit=64 * 1024 * 1024)
            async with asyncio.timeout(config.get("session_timeout_s", 1200)):
                process.stdin.write(prompt.encode())
                await process.stdin.drain()
                process.stdin.close()
                async for line in process.stdout:
                    raw.write(line)
                    raw.flush()
                    event = json.loads(line)
                    timed.write(json.dumps({"received_ns": time.time_ns(), "event": event}) + "\n")
                    timed.flush()
                    if event["type"] == "thread.started":
                        thread_id = event["thread_id"]
                await process.wait()
        except TimeoutError:
            metadata["timeout"] = True
        except Exception as exc:
            metadata["error"] = str(exc)
        finally:
            if process:
                if process.returncode is None:
                    process.kill()
                await process.wait()
            metadata.update(exit_code=process.returncode if process else None, ended_ns=time.time_ns(), thread_id=thread_id)
            if thread_id:
                home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
                rollouts = list((home / "sessions").rglob(f"*{thread_id}.jsonl"))
                if len(rollouts) == 1:
                    shutil.copyfile(rollouts[0], output / "rollout.jsonl")
            (output / "result.json").write_text(json.dumps(metadata, indent=2) + "\n")
            await asyncio.to_thread(timing.finish, metadata["exit_code"] == 0 and not metadata["timeout"] and not metadata.get("error"))
    return outcome(output)
