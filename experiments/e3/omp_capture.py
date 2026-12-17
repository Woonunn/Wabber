"""Capture Oh My Pi CLI events using the existing isolated benchmark MCP runtime."""

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from experiments.e3.codex_capture import prompt_for
from experiments.e3.omp_api_timing import TimingProxy


def check_runtime(model: dict) -> dict:
    """Fail before Docker or model calls if the pinned CLI or credential is absent."""
    binary = shutil.which(os.environ.get("OMP_BINARY", "omp"))
    if not binary:
        raise RuntimeError("Install Oh My Pi " + model["omp_version"] + "; set OMP_BINARY if it is not on PATH")
    version = subprocess.check_output([binary, "--version"], text=True, timeout=30).strip()
    if version.removeprefix("omp/").removeprefix("omp ") != model["omp_version"]:
        raise ValueError(f"Expected OMP {model['omp_version']}, found {version}")
    if not os.environ.get(model["api_key_env"]):
        raise ValueError("Missing environment variable: " + model["api_key_env"])
    with Path(binary).open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"binary": binary, "version": version, "sha256": checksum}


def prepare_request(task: dict, config: dict, output: Path, workload: str, working: Path, uid: str,
                    binary: str, *, prompt: str | None = None) -> tuple[list[str], dict]:
    """Write isolated OMP config without credentials or sealed scoring answers."""
    model = config["model"]
    agent_dir = output / "omp-agent"
    agent_dir.mkdir()
    (output / "sessions").mkdir()
    (output / "prompt.txt").write_text(prompt if prompt is not None else prompt_for(task, workload, uid))
    settings = {"enabledProviders": [], "memory": {"backend": "off"}, "goal": {"enabled": False},
                "plan": {"enabled": False},
                "tools": {"xdev": False}, "mcp": {"enableProjectConfig": False, "startupTimeoutMs": 0},
                "retry": {"enabled": model["retries"] > 0, "maxRetries": model["retries"],
                          "modelFallback": False, "waitForUsageReset": False}}
    models = {"providers": {"openrouter": {
        "baseUrl": model["base_url"], "apiKey": model["api_key_env"], "api": "openai-completions",
        "models": [{"id": model["name"], "name": model["name"], "reasoning": True, "input": ["text"],
                    "contextWindow": model["context_window"], "maxTokens": model["max_tokens"],
                    "compat": {"extraBody": {**model["extra_body"], "temperature": model["temperature"],
                                             "top_p": model["top_p"]}}}]}}}
    mcp = {"mcpServers": {"benchmark": {"type": "http", "url": config["tool"]["endpoint"] + "/mcp",
                                       "timeout": 240000}}}
    # JSON is valid YAML; avoid adding a YAML dependency just to write these files.
    for name, value in (("config.yml", settings), ("models.yml", models), ("mcp.json", mcp)):
        (agent_dir / name).write_text(json.dumps(value, indent=2) + "\n")
    names = [t["name"] for t in task["tool_definitions"]]
    if workload == "ClaudeCodeReview":
        names.append("repo_git_select_repository")
    if any(not name.replace("_", "").isalnum() or len("mcp__benchmark_" + name) > 64 for name in names):
        raise ValueError("Benchmark tool name needs OMP name normalization")
    command = [binary, "--print", "--mode", "json", "--provider", "openrouter", "--model", model["name"],
               "--cwd", str(working), "--config", str(agent_dir / "config.yml"),
               "--session-dir", str(output / "sessions"), "--no-tools", "--tools",
               ",".join("mcp__benchmark_" + name for name in dict.fromkeys(names)),
               "--no-extensions", "--no-skills", "--no-rules", "--no-context-files", "--no-title",
               "--no-lsp", "--no-prewalk", "--approval-mode", "yolo"]
    if model.get("system_prompt"):
        command.extend(["--system-prompt", model["system_prompt"]])
    env = {k: v for k, v in os.environ.items() if k not in {"OMP_PROFILE", "PI_PROFILE"}}
    env.update(PI_CODING_AGENT_DIR=str(agent_dir), OMP_MCP_REQUIRE_READY="1", OMP_MCP_TIMEOUT_MS="240000")
    return command, env


def outcome(directory: Path) -> dict:
    """Audit native completion and sum each assistant message's usage exactly once."""
    result = json.loads((directory / "result.json").read_text())
    events, parse_error = [], None
    for number, line in enumerate((directory / "events.jsonl").read_text().splitlines(), 1):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            parse_error = f"Invalid or interrupted native event at line {number}"
            break
    sessions = [e for e in events if e.get("type") == "session"]
    ended = any(e.get("type") == "agent_end" for e in events)
    messages = [e["message"] for e in events if e.get("type") == "message_end"
                and e.get("message", {}).get("role") == "assistant"]
    calls = [e for e in events if e.get("type") == "tool_execution_end"]
    actual_models = sorted({m["model"] for m in messages if m.get("model")})
    # OMP retains failed attempts even after auto_retry_end reports a successful recovery.
    final_message = messages[-1] if messages else {}
    failed_message = final_message.get("stopReason") != "stop"
    complete = bool(sessions and ended and result.get("ended_ns")) and not result["timeout"] and not parse_error
    success = (complete and result["exit_code"] == 0 and not result.get("error") and bool(messages)
               and not failed_message and actual_models == [result["model"]])
    return {"capture_status": "complete" if complete else "incomplete",
            "task_status": "agent_completed" if success else "failed", "business_success": None,
            "validation": {"status": "not_evaluated"},
            "failure_origin": None if success else "timeout" if result["timeout"] else "omp",
            "request_id": sessions[0]["id"] if sessions else result["uid"], "trace": str(directory.resolve()),
            "tool_calls": len(calls), "successful_tool_calls": sum(not c.get("isError", False) for c in calls),
            "usage": {key: sum((m.get("usage") or {}).get(key, 0) or 0 for m in messages)
                      for key in ("input", "output", "cacheRead", "cacheWrite", "totalTokens")},
            "model": result["model"], "actual_models": actual_models,
            "llm_api_timing": result.get("llm_api_timing", {"complete": False}),
            "recovered_error_messages": sum(m.get("stopReason") in {"error", "aborted"} for m in messages[:-1]),
            "error": result.get("error") or parse_error or ("Session timeout" if result["timeout"] else None)
                     or (final_message.get("errorMessage") if failed_message else None)}


async def run(task_id: str, config: dict, output: Path, *, manifest: Path, workload: str,
              resume_id: str | None = None, uid: str | None = None, prompt: str | None = None) -> dict:
    """Run once; preserve native events/session files and partial traces on failure."""
    runtime = await asyncio.to_thread(check_runtime, config["model"])
    output.mkdir(parents=True, exist_ok=False)
    task = next(t for t in json.loads(manifest.read_text())["tasks"] if t["task_id"] == task_id)
    uid = uid or uuid.uuid4().hex
    result = {"uid": uid, "model": config["model"]["name"], "runtime": runtime,
              "started_ns": time.time_ns(), "timeout": False,
              "limits": "Native OMP trace, not LangGraph Replay. API timing uses upstream HTTP stream lifetimes. "
                        "OMP seed is not configured."}
    # Outside the repository so OMP cannot discover benchmark fixtures as project context.
    with tempfile.TemporaryDirectory(prefix="wabber-omp-") as temporary:
        command, env = prepare_request(task, config, output, workload, Path(temporary), uid, runtime["binary"], prompt=prompt)
        if resume_id:
            previous = output.parent / f"{int(output.name) - 1:02d}" / "sessions"
            sessions = list(previous.rglob("*.jsonl"))
            matching = []
            for path in sessions:
                with path.open() as stream:
                    header = next((row for row in map(json.loads, stream) if row.get("type") == "session"), {})
                    if header.get("id") == resume_id:
                        matching.append(path)
            if len(matching) != 1:
                raise ValueError("Expected exactly one previous OMP session to resume")
            # Copy before resuming so a repair cannot mutate the preceding round's evidence.
            resumed = output / "sessions" / matching[0].name
            shutil.copyfile(matching[0], resumed)
            command.extend(["--resume", str(resumed)])
        proxy = TimingProxy(output, config["model"]["base_url"], config["model"]["name"])
        models_path = output / "omp-agent/models.yml"
        models = json.loads(models_path.read_text())
        models["providers"]["openrouter"]["baseUrl"] = proxy.base_url
        models_path.write_text(json.dumps(models, indent=2) + "\n")
        result["command"] = command
        process = None
        expected_messages = 0
        with (output / "events.jsonl").open("wb") as raw, (output / "timed-events.jsonl").open("w") as timed, \
             (output / "stderr.log").open("wb") as err:
            try:
                process = await asyncio.create_subprocess_exec(*command, cwd=temporary, env=env,
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=err, limit=64 * 1024 * 1024)
                async with asyncio.timeout(config["model"].get("session_timeout_s", config.get("session_timeout_s", 1200))):
                    process.stdin.write((output / "prompt.txt").read_bytes())
                    await process.stdin.drain()
                    process.stdin.close()
                    async for line in process.stdout:
                        raw.write(line)
                        raw.flush()
                        event = json.loads(line)
                        timed.write(json.dumps({"received_ns": time.time_ns(), "event": event}) + "\n")
                        timed.flush()
                        if event.get("type") == "message_end" and event.get("message", {}).get("role") == "assistant":
                            if event["message"].get("stopReason") not in {"error", "aborted"}:
                                expected_messages += 1
                            answer = "\n".join(c["text"] for c in event["message"].get("content", []) if c.get("type") == "text")
                            (output / "answer.txt").write_text(answer)
                    await process.wait()
            except TimeoutError:
                result["timeout"] = True
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                if process:
                    if process.returncode is None:
                        process.kill()
                    await process.wait()
                result.update(exit_code=process.returncode if process else None, ended_ns=time.time_ns())
                result["llm_api_timing"] = await asyncio.to_thread(
                    proxy.finish, result["exit_code"] == 0 and not result["timeout"] and not result.get("error"),
                    expected_messages)
                (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return outcome(output)
