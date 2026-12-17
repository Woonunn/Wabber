"""Try two unmodified Gaia2 scenarios with the official ARE agent and two models."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/e3-gaia2-pilot"
MODELS = ("qwen3.5-27b", "deepseek-v4.1-flash")


def encoded(value: object) -> bytes:
    """Use the upstream app-state JSON representation with explicit UTF-8 sizing."""
    from are.simulation.utils import make_serializable

    return json.dumps(make_serializable(value), ensure_ascii=False, allow_nan=False).encode()


def checksum(path: Path) -> str:
    """Hash a sealed artifact without exposing its contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: object) -> None:
    """Atomically publish an experiment artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def append(path: Path, value: dict) -> None:
    """Retain each completed measurement before the next operation starts."""
    with path.open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def api_messages(messages: list[dict]) -> list[dict]:
    """Match upstream LiteLLM role conversion without silently dropping attachments."""
    converted = []
    for message in messages:
        role = {"tool-call": "assistant", "tool-response": "user"}.get(message["role"], message["role"])
        if role not in {"system", "assistant", "user"} or message.get("attachments"):
            raise ValueError("Unsupported role or multimodal input in this text-only pilot")
        converted.append({"role": role, "content": message.get("content", "")})
    return converted


def load_scenario(path: Path):
    """Use the official importer without exposing oracle actions to the agent."""
    from are.simulation.benchmark.scenario_loader import load_scenario as upstream_load

    scenario, _ = upstream_load(path.read_text(), path.stem, False)
    if scenario is None:
        raise ValueError("Official importer rejected scenario: " + str(path))
    return scenario


def prepare() -> None:
    """Select before model calls: first two dataset-order scenarios in the first universe."""
    import pyarrow.parquet as pq

    if (OUTPUT / "plan.json").exists():
        raise FileExistsError("Preserve the sealed pilot")
    rows = pq.read_table(OUTPUT / "sources/execution-validation.parquet").to_pylist()
    universe = rows[0]["scenario_id"].rsplit("_", 1)[0]
    selected = [(index, row) for index, row in enumerate(rows)
                if row["scenario_id"].rsplit("_", 1)[0] == universe][:2]
    tasks = []
    for index, row in selected:
        path = OUTPUT / "tasks" / (row["scenario_id"] + ".json")
        path.parent.mkdir(exist_ok=True)
        path.write_text(row["data"])
        data = json.loads(row["data"])
        tasks.append({"id": row["scenario_id"], "row_id": row["id"], "row_index": index,
                      "path": str(path), "sha256": checksum(path),
                      "user_messages": [a["value"] for e in data["events"] if e["event_type"] == "USER"
                                        for a in e.get("action", {}).get("args", []) if a["name"] == "content"],
                      "derivation": None})
    parent = json.loads((ROOT / "traces/codex/deepseek-v4.1-flash/three-workloads-213/2026-11-08/raw/plan.json").read_text())
    source = OUTPUT / "sources/are"
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    source_files = [Path(__file__), *source.joinpath("are").rglob("*.py"), source / "requirements.txt"]
    plan = {"tasks": tasks, "models": list(MODELS), "source_commit": source_commit,
            "dataset": json.loads((OUTPUT / "dataset-source.json").read_text()),
            "selection": "First two execution/validation rows sharing the first row's universe; no model/cost feedback.",
            "harness": "Unmodified official ARE default ReAct JSON agent; not Codex and not a leaderboard submission.",
            "api_base_url": parent["api_base_url"], "api_key_env": parent["api_key_env"],
            "model_settings": {"enable_thinking": True, "max_tokens": 8192, "temperature": 0},
            "judge_model": "qwen3.5-27b",
            "grading": "Official GraphPerEventJudge and original oracle graph, with a declared nondefault Qwen judge; exploratory only.",
            "attempts_per_cell": 1, "max_tool_calls": 80, "timeout_s": 900,
            "S": "Backend app JSON snapshot demand per tool: pre-call read; post-call write on declared write or detected backend change. Repeated snapshots counted. Not field-level reads, RSS or actual OSS traffic.",
            "D": "Candidate streamed chat-completion HTTP request through EOF; all attempts retained; judge, tools and scheduling excluded.",
            "state_scope": "Official env.get_apps_state(): backend apps, excluding AUI/System/InternalContacts. Files tree metadata is measurable; file payload coverage is incomplete if Files tools are used.",
            "cloud": "No FC/Session runs; native JSON roundtrip audit does not certify event queue/clock restoration.",
            "files": {str(p.resolve()): checksum(p) for p in source_files},
            "dependencies": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}
    write(OUTPUT / "plan.json", plan)
    write(OUTPUT / "seal.json", {"plan_sha256": checksum(OUTPUT / "plan.json")})
    print(json.dumps({"selected": [t["id"] for t in tasks], "models": MODELS, "source_commit": source_commit}))


def verified_plan() -> dict:
    """Reject changed tasks, sources and producer before any model invocation."""
    assert checksum(OUTPUT / "plan.json") == json.loads((OUTPUT / "seal.json").read_text())["plan_sha256"]
    plan = json.loads((OUTPUT / "plan.json").read_text())
    for name, expected in plan["files"].items():
        if checksum(Path(name)) != expected:
            raise ValueError("Sealed source changed: " + name)
    for task in plan["tasks"]:
        assert checksum(Path(task["path"])) == task["sha256"]
    assert checksum(OUTPUT / "sources/execution-validation.parquet") == plan["dataset"]["sha256"]
    return plan


def backend_snapshot(env) -> dict:
    """Enumerate explicit backend objects using the official snapshot boundary."""
    states = env.get_apps_state()["apps"]
    return {state["app_name"]: {"bytes": len(payload := encoded(state)),
                               "sha256": hashlib.sha256(payload).hexdigest()}
            for state in states}


def snapshot_accesses(snapshot: dict, operation: str) -> list[dict]:
    """Count each transported backend object once per snapshot boundary."""
    return [{"object_id": "app:" + name, "operation": operation, **metadata}
            for name, metadata in snapshot.items()]


def tool_accesses(before: dict, after: dict, declared_write: bool, backend_tool: bool) -> list[dict]:
    """Keep stateless/controller calls out; preserve declared or observed backend writes."""
    if not backend_tool:
        return []
    accesses = snapshot_accesses(before, "read")
    if declared_write or before != after:
        accesses += snapshot_accesses(after, "write")
    return accesses


def roundtrip_audit(apps) -> list[dict]:
    """Restore fresh instances; copying resource owners can delete live filesystem paths."""
    results = []
    for app in apps:
        before = None
        try:
            before = encoded(app.get_state())
            parameters = inspect.signature(type(app)).parameters
            clone = type(app)(**({"name": app.name} if "name" in parameters else {}))
            clone.name = app.name
            clone.load_state(json.loads(before))
            after = encoded(clone.get_state())
            ok, error = json.loads(before) == json.loads(after), None
        except Exception as exc:
            ok, error = False, type(exc).__name__ + ": " + str(exc)[:500]
        results.append({"app": app.name, "bytes": len(before) if before is not None else None,
                        "json_roundtrip_equal": ok, "error": error})
    return results


def check() -> None:
    """Audit original oracle execution and state roundtrips before paid candidate calls."""
    from are.simulation.environment import Environment, EnvironmentConfig

    plan = verified_plan()
    rows = []
    for task in plan["tasks"]:
        scenario = load_scenario(Path(task["path"]))
        scenario.initialize()
        declared = {a.name for a in scenario.serialized_apps}
        loaded = {a.name for a in scenario.apps}
        assert declared <= loaded, {"missing_original_apps": sorted(declared - loaded)}
        assert not any("python" in t.name.lower() or "execute_code" in t.name.lower() for t in scenario.get_tools())
        initial = roundtrip_audit(scenario.apps)
        env = Environment(EnvironmentConfig(oracle_mode=True, queue_based_loop=True, start_time=scenario.start_time))
        try:
            env.run(scenario)
            events = env.event_log.list_view()
            failures = [e.metadata.exception for e in events if e.failed()]
            rows.append({"id": task["id"], "original_apps_loaded": sorted(loaded),
                         "tools": [t.name for t in scenario.get_tools()], "oracle_success": not failures,
                         "oracle_errors": [str(e) for e in failures], "oracle_event_count": len(events),
                         "initial_roundtrip": initial, "post_oracle_roundtrip": roundtrip_audit(scenario.apps),
                         "backend_snapshot": backend_snapshot(env),
                         "FaaS_ready": False, "event_clock_queue_restore": "not implemented or certified"})
        finally:
            env.stop()
        write(OUTPUT / "preflight.json", {"cases": rows, "candidate_model_calls": 0})
        print(json.dumps({"id": task["id"], "oracle_success": not failures,
                          "snapshot_MiB": sum(x["bytes"] for x in rows[-1]["backend_snapshot"].values()) / 2**20,
                          "roundtrip_failures": [r["app"] for r in rows[-1]["post_oracle_roundtrip"] if not r["json_roundtrip_equal"]]}), flush=True)
        if failures:
            raise RuntimeError("Original oracle cannot execute; do not launch candidate models")


def worker(model: str, identity: str) -> None:
    """Run one original task with native ARE scheduling, tools and official graph judging."""
    from dotenv import load_dotenv
    import httpx
    from are.simulation.agents.agent_builder import AgentBuilder
    from are.simulation.agents.llm.llm_engine import LLMEngine
    from are.simulation.agents.default_agent.tools.json_action_executor import JsonActionExecutor
    from are.simulation.scenario_runner import ScenarioRunner
    from are.simulation.scenarios.config import ScenarioRunnerConfig
    from are.simulation.scenarios.scenario_imported_from_json.utils import preprocess_scenario
    from are.simulation.validation.configs import GraphPerEventJudgeConfig

    plan = verified_plan()
    task = next(t for t in plan["tasks"] if t["id"] == identity)
    folder = OUTPUT / "runs" / model / identity
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "started.json", {"model": model, "task": identity, "started_ns": time.time_ns()})
    load_dotenv(ROOT / ".env")
    key = os.environ[plan["api_key_env"]]
    client = httpx.Client(base_url=plan["api_base_url"].rstrip("/") + "/", timeout=240,
                         headers={"Authorization": "Bearer " + key})
    api, calls, environment = [], [], []
    phase = "preprocessing"

    class ApiGateError(BaseException):
        """Escape ARE's recoverable agent-error loop on transport/configuration failures."""

    class Engine(LLMEngine):
        def __init__(self, name: str, role: str):
            super().__init__(name)
            self.role = role

        def chat_completion(self, messages, stop_sequences=None, **kwargs):
            if any(not call["complete"] for call in api):
                raise ApiGateError("A previous API call failed; no automatic integration retries")
            record = {"role": self.role, "model": self.model_name, "phase": phase,
                      "started_ns": time.time_ns(), "complete": False}
            text, reasoning = "", ""
            append(folder / "llm-events.jsonl", {"event": "start", **record})
            try:
                payload = {"model": self.model_name, "messages": api_messages(messages), "stream": True,
                           "stream_options": {"include_usage": True},
                           "max_tokens": plan["model_settings"]["max_tokens"],
                           "temperature": plan["model_settings"]["temperature"],
                           "enable_thinking": plan["model_settings"]["enable_thinking"]}
                with client.stream("POST", "chat/completions", json=payload) as response:
                    record["http_status"] = response.status_code
                    if response.status_code != 200:
                        detail = response.read().decode(errors="replace").replace(key, "[REDACTED]")[:1000]
                        raise RuntimeError(f"HTTP {response.status_code}: {detail}")
                    finish = None
                    saw_done = False
                    for line in response.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        body = line[5:].strip()
                        if body == "[DONE]":
                            saw_done = True
                            continue
                        chunk = json.loads(body)
                        if chunk.get("error"):
                            raise RuntimeError("API stream error: " + str(chunk["error"]).replace(key, "[REDACTED]"))
                        if chunk.get("usage"):
                            record["usage"] = chunk["usage"]
                        if chunk.get("choices"):
                            choice = chunk["choices"][0]
                            delta = choice.get("delta", {})
                            text += delta.get("content") or ""
                            reasoning += delta.get("reasoning_content") or ""
                            finish = choice.get("finish_reason") or finish
                    record["finish_reason"] = finish
                    record["complete"] = finish == "stop" and saw_done
                if not record["complete"]:
                    raise RuntimeError("Incomplete model response: " + str(finish))
                value = text
                for token in stop_sequences or []:
                    value = value.split(token)[0]
                return value, None
            except Exception as exc:
                record["error"] = type(exc).__name__ + ": " + str(exc)[:1000]
                raise ApiGateError(record["error"]) from exc
            finally:
                record["ended_ns"] = time.time_ns()
                record["duration_s"] = (record["ended_ns"] - record["started_ns"]) / 1e9
                api.append(record)
                append(folder / "llm-api-calls.jsonl", record)
                append(folder / "llm-responses.jsonl", {"role": self.role, "text": text, "reasoning": reasoning})
                print(json.dumps({"model": model, "task": identity, "role": self.role,
                                  "api_seconds": round(record["duration_s"], 2), "complete": record["complete"]}), flush=True)

    candidate = Engine(model, "candidate")
    judge = Engine(plan["judge_model"], "judge")

    class Factory:
        def create_engine(self, engine_config, mock_responses=None):
            assert not mock_responses
            return candidate

    class Builder(AgentBuilder):
        def build(self, agent_config, env=None, mock_responses=None):
            environment.append(env)
            return super().build(agent_config, env, mock_responses)

    original = JsonActionExecutor.execute_tool_call

    def observed(executor, action, *args, **kwargs):
        env = environment[-1]
        started = time.time_ns()
        before = backend_snapshot(env)
        result, error = None, None
        tool = executor.tools.get(action.tool_name)
        try:
            if len(calls) >= plan["max_tool_calls"]:
                raise RuntimeError("Predeclared tool call budget exhausted")
            result = original(executor, action, *args, **kwargs)
            return result
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)[:1000]
            raise
        finally:
            after = backend_snapshot(env)
            app_tool = getattr(tool, "app_tool", None)
            declared_write = bool(app_tool and app_tool.write_operation)
            changed = before != after
            backend_tool = bool(app_tool and app_tool.app_name not in {"AgentUserInterface", "SystemApp"})
            accesses = tool_accesses(before, after, declared_write, backend_tool)
            row = {"tool": action.tool_name, "args": action.arguments, "started_ns": started,
                   "ended_ns": time.time_ns(), "declared_write": declared_write, "backend_changed": changed,
                   "logical_state": {"contract": "are-backend-snapshot-v1", "complete": not action.tool_name.startswith("Files__"),
                                     "accesses": accesses},
                   "result": str(result), "error": error}
            calls.append(row)
            append(folder / "tool-calls.jsonl", row)
            print(json.dumps({"model": model, "task": identity, "tool": action.tool_name,
                              "snapshot_bytes": sum(x["bytes"] for x in accesses)}), flush=True)

    validation, error = None, None
    began = time.time_ns()
    try:
        scenario = load_scenario(Path(task["path"]))
        preprocess_scenario(scenario, GraphPerEventJudgeConfig(engine=judge), max_scenario_duration=plan["timeout_s"])
        assert scenario.judge is not None
        phase = "candidate"
        JsonActionExecutor.execute_tool_call = observed
        runner = ScenarioRunner(agent_builder=Builder(Factory()))
        config = ScenarioRunnerConfig(model=model, model_provider="openai", agent="default", max_turns=1,
                                      use_custom_logger=False, simulated_generation_time_mode="measured")
        validation = runner.run(config, scenario)
        write(folder / "official-validation.json", json.loads(encoded(validation)))
    except BaseException as exc:
        error = type(exc).__name__ + ": " + str(exc)[:1500]
        (folder / "exception.txt").write_text(traceback.format_exc())
    finally:
        JsonActionExecutor.execute_tool_call = original
        phase = "export"
        for env in environment:
            env.stop()
            if env.thread is not None:
                env.join()
            write(folder / "final-environment-state.json", env.get_state())
            write(folder / "official-event-log.json", json.loads(encoded(env.event_log.to_dict())))
            write(folder / "roundtrip-audit.json", roundtrip_audit(list(env.apps.values())))
        candidate_api = [r for r in api if r["role"] == "candidate"]
        accesses = [a for c in calls for a in c["logical_state"]["accesses"]]
        measured = bool(calls) and all(c["logical_state"]["complete"] for c in calls)
        result = {"id": identity, "model": model, "harness": "ARE default ReAct JSON",
                  "success": bool(validation and validation.success is True and not error and measured
                                  and candidate_api and all(c["complete"] for c in candidate_api)),
                  "official_success": validation.success if validation else None, "error": error,
                  "D_complete": bool(candidate_api) and all(c["complete"] for c in candidate_api),
                  "D_api_s": sum(r["duration_s"] for r in candidate_api), "api_calls": len(candidate_api),
                  "judge_calls": sum(r["role"] == "judge" for r in api),
                  "S_complete": measured, "S_total_MiB": sum(a["bytes"] for a in accesses) / 2**20,
                  "tool_calls": len(calls), "wall_s": (time.time_ns() - began) / 1e9,
                  "cloud_eligible": False, "cloud_eligibility_reason": "Event clock/queue restoration not certified",
                  "validation_configuration": "Official graph evaluator, nondefault Qwen3.5-27B judge"}
        write(folder / "result.json", result)
        print(json.dumps(result), flush=True)
        client.close()


def run() -> None:
    """Run bounded independent processes and retain every terminal result, including failures."""
    plan = verified_plan()
    preflight = json.loads((OUTPUT / "preflight.json").read_text())
    assert len(preflight["cases"]) == 2 and all(r["oracle_success"] for r in preflight["cases"])
    for task in plan["tasks"]:
        for model in plan["models"]:
            folder = OUTPUT / "runs" / model / task["id"]
            if (folder / "result.json").exists():
                continue
            if folder.exists():
                raise RuntimeError("Preserve interrupted attempt: " + str(folder))
            log = OUTPUT / "logs" / (model + "-" + task["id"] + ".log")
            log.parent.mkdir(exist_ok=True)
            with log.open("w") as stream:
                completed = subprocess.run([sys.executable, "-m", "experiments.e3.gaia2_pilot", "worker",
                                            "--model", model, "--identity", task["id"]], cwd=ROOT,
                                           stdout=stream, stderr=subprocess.STDOUT, timeout=plan["timeout_s"] + 180)
            if completed.returncode or not (folder / "result.json").exists():
                raise RuntimeError("Worker failed before receipt: " + str(log))
            row = json.loads((folder / "result.json").read_text())
            print(json.dumps(row), flush=True)
            if row["error"] or not row["D_complete"] or not row["S_complete"]:
                raise RuntimeError("Integration/measurement gate failed; inspect the retained attempt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "run", "worker"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--identity")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if args.action == "worker":
        worker(args.model, args.identity)
    else:
        {"prepare": prepare, "check": check, "run": run}[args.action]()
