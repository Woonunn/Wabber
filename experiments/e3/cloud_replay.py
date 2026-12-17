"""Prepare, deploy and replay successful frozen Codex traces on Ali cloud."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv

from atsuite.runtime import InvocationRequest, create_runtime_adapter
from atsuite.scheduler import ToolAccess
from atsuite_sdk.workflow import Trace
from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import load_rows

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("qwen3.5-27b", "deepseek-v4.1-flash")
PROVIDERS = ("ali_fc", "ali_agentrun")
WORKLOADS = ("Filesystem", "Retail", "ScientificComputation")


def write(path: Path, value: dict) -> None:
    """Keep derived receipts readable, without overwriting original captures."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def prepare(output: Path) -> dict:
    """Audit the inclusion policy before copying any cloud inputs."""
    if (output / "selection.json").exists():
        raise FileExistsError("Keep the existing sealed selection")
    output.mkdir(parents=True, exist_ok=True)
    rows, excluded, evidence = [], [], {}
    for model in MODELS:
        included, omitted, files = load_rows(ROOT / "traces/catalog.json", "codex", model)
        assert len(included) == (207 if model == MODELS[0] else 213)
        rows.extend(included)
        excluded.extend({**r, "model": model} for r in omitted)
        evidence.update(files)
    assert len(rows) == 420 and all(r["business_passed"] and r["capture_complete"] for r in rows)
    payload = output / "image/replay"
    payload.mkdir(parents=True)
    tasks = {}
    for row in rows:
        source = Path(row["directory"])
        key = row["model"] + "--" + row["task"]
        row["key"] = key
        spec = json.loads((source / "replay.json").read_text())
        tasks[key] = spec
        if row["workload"] == "Filesystem":
            target = payload / "filesystem" / row["task"]
            if not target.exists():
                shutil.copytree(source / "inputs", target / "inputs")
        elif row["workload"] == "ScientificComputation":
            (payload / "solutions").mkdir(exist_ok=True)
            shutil.copyfile(source / "solution.npz", payload / "solutions" / (key + ".npz"))
    write(payload / "tasks.json", tasks)
    pilot = ROOT / "results/e3-workload-pilot"
    shutil.copyfile(pilot / "sources/tau2-bench/data/tau2/domains/retail/db.json", payload / "retail-db.json")
    for source, name in [(pilot / "deps", "deps"),
                         (pilot / "sources/tau2-bench/src/tau2", "tau2"),
                         (pilot / "sources/tau2-bench/data", "tau-data"),
                         (ROOT / "results/e3-factorial-selection/filesystem-server", "filesystem-server")]:
        shutil.copytree(source, payload / name, copy_function=os.link,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    compact_inputs(payload)
    image = output / "image"
    shutil.copytree(ROOT / "atsuite_sdk", image / "atsuite_sdk", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(ROOT / "experiments/e3/cloud_replay_tools.py", image / "cloud_replay_tools.py")
    shutil.copyfile(ROOT / "benchmarks/ScientificComputation/nodes/tensor_workspace/implementation.py", image / "cloud_scientific.py")
    (image / "implementation.py").write_text("import cloud_replay_tools\n")
    (image / "mcp/Tools").mkdir(parents=True)
    (image / "mcp/Tools/implementation.py").write_text("import cloud_replay_tools\n")
    write(image / "atsuite-manifest.json", {"allowed_tools": ["replay_initialize", "replay_tool", "replay_verify"]})
    (image / "Dockerfile").write_text(
        "FROM atsuite-function-e3stateful-e3statealifc:latest\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends nodejs && rm -rf /var/lib/apt/lists/*\n"
        "COPY replay /app/replay\nCOPY atsuite_sdk /app/atsuite_sdk\n"
        "COPY cloud_replay_tools.py cloud_scientific.py implementation.py atsuite-manifest.json /app/\nCOPY mcp /app/mcp\n"
        'ENV OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 ATSUITE_NODE_MODULE=implementation ATSUITE_ALLOW_STATE_BOOTSTRAP=false\n'
    )
    selection = {"rows": rows, "excluded": excluded, "source_sha256": evidence,
                 "counts": dict(Counter(r["model"] for r in rows)),
                 "cloud_replays_planned": len(rows) * 2, "model_calls": 0,
                 "policy": "Only catalog business_passed=true and capture_complete=true; verified grading reviews accepted."}
    write(output / "selection.json", selection)
    return {k: v for k, v in selection.items() if k not in {"rows", "excluded", "source_sha256"}}


def compact_inputs(payload: Path) -> None:
    """Audit bit-identical regeneration of only the large, declared synthetic matrices."""
    import numpy as np

    plan = json.loads((ROOT / "traces/datasets/scientific-71/plan.json").read_text())
    target = payload / "scientific"
    target.mkdir(exist_ok=True)
    recipes = {}
    for task in plan["tasks"]:
        definition = task["definition"]
        filename = definition["readiness"]["inputs"]["files"][0]["name"]
        source = ROOT / "traces/datasets/scientific-71/inputs" / filename
        if source.stat().st_size < 10 * 1024**2:
            if not (target / filename).exists():
                os.link(source, target / filename)
            continue
        recipe = definition["problem"]
        size, responses, seed = recipe["size"], recipe["responses"], recipe["seed"]
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(size, size)) / np.sqrt(size) + 2 * np.eye(size)
        b = rng.normal(size=(size, responses))
        with np.load(source, allow_pickle=False) as original:
            assert np.array_equal(a, original["A"]) and np.array_equal(b, original["B"]), filename
        recipes[filename] = {"size": size, "responses": responses, "seed": seed,
                             "A_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
                             "B_sha256": hashlib.sha256(b.tobytes()).hexdigest(), "original_file_sha256": digest(source)}
    write(payload / "scientific-recipes.json", recipes)


def deploy(output: Path) -> dict:
    """Create isolated functions using ATSuite's existing FC Session deployment semantics."""
    from alibabacloud_fc20230330 import models
    from atsuite.ali.ali import Ali
    from atsuite.ali.sls import AliSLS

    client = Ali().get_fc_client()
    image_id = subprocess.check_output(["docker", "image", "inspect", "e3-codex-replay:20261109-final", "--format", "{{.Id}}"], text=True).strip()
    image = os.environ["DOCKERHUB_NAME"] + ":e3-codex-replay-" + image_id.split(":")[1][:16]
    subprocess.run(["docker", "tag", image_id, image], check=True)
    subprocess.run(["docker", "push", image], check=True)
    sls = AliSLS(project=os.environ.get("ATSUITE_ALI_SLS_PROJECT", "atsuite"),
                 location=os.environ.get("ATSUITE_ALI_SLS_LOCATION", "us-east-1"))
    deployments_path = output / "deployments.json"
    deployments = json.loads(deployments_path.read_text()) if deployments_path.exists() else {}
    for workload in WORKLOADS:
        for provider in PROVIDERS:
            key = workload + ":" + provider
            name = "e3codex-" + {"Filesystem": "fs", "Retail": "retail", "ScientificComputation": "sci"}[workload]
            name += "-fc-function" if provider == "ali_fc" else "-session-mcp"
            session = provider == "ali_agentrun"
            if key not in deployments:
                sls.create_logstore(name)
            env = {"OSS_ACCESS_KEY_ID": os.environ["OSS_ACCESS_KEY_ID"],
                   "OSS_ACCESS_KEY_SECRET": os.environ["OSS_ACCESS_KEY_SECRET"],
                   "PROVIDER": provider, "PROJECT": "wabber", "ATSUITE_OSS_INTERNAL": "true",
                   "ATSUITE_STATE_SERVICE": name, "ATSUITE_MCP_NAME": name,
                   "ATSUITE_RUNTIME": "mcp" if session else "function", "E3_REPLAY_WORKLOAD": workload}
            kwargs = dict(function_name=name, runtime="custom-container", cpu=2, memory_size=4096,
                          disk_size=10240, timeout=900, instance_concurrency=200 if session else 1,
                          custom_container_config=models.CustomContainerConfig(image=image, port=8000 if session else 9000,
                              command=["python", "-m", "atsuite_sdk.mcp_server" if session else "atsuite_sdk.function"]),
                          environment_variables=env, log_config=models.LogConfig(project=sls.project, logstore=name,
                              enable_instance_metrics=True, enable_request_metrics=True))
            if session:
                kwargs.update(session_affinity="MCP_STREAMABLE", instance_isolation_mode="SESSION_EXCLUSIVE",
                              session_affinity_config=json.dumps({"sessionConcurrencyPerInstance": 1,
                                  "SessionTTLInSeconds": 1800, "SessionIdleTimeoutInSeconds": 300}))
            trigger = name + "-trigger"
            if key in deployments:
                updates = {k: v for k, v in kwargs.items() if k != "function_name"}
                client.update_function(name, models.UpdateFunctionRequest(body=models.UpdateFunctionInput(**updates)))
            else:
                client.create_function(models.CreateFunctionRequest(body=models.CreateFunctionInput(**kwargs)))
                client.create_trigger(name, models.CreateTriggerRequest(body=models.CreateTriggerInput(trigger_name=trigger,
                    trigger_type="http", trigger_config=json.dumps({"authType": "anonymous", "disableURLInternet": False,
                                                                   "methods": ["GET", "POST", "PUT", "DELETE"]}))))
            endpoint = client.get_trigger(name, trigger).body.http_trigger.url_internet
            current = client.get_function(name, models.GetFunctionRequest()).body
            deployments[key] = {"name": name, "workload": workload, "provider": provider,
                                "endpoint": endpoint, "cpu": current.cpu, "memory_mb": current.memory_size,
                                "disk_mb": current.disk_size, "image": image, "image_id": image_id,
                                "session_affinity": current.session_affinity, "logstore": name, "project": sls.project,
                                "provider_scope": "ATSuite ali_agentrun: FC MCP_STREAMABLE + SESSION_EXCLUSIVE; not separate AgentRun API"}
            write(output / "deployments.json", deployments)
            print(json.dumps({"deployed": key, "function": name}), flush=True)
    deadline = time.monotonic() + 900
    pending = list(deployments.values())
    while pending:
        waiting = []
        for deployment in pending:
            current = client.get_function(deployment["name"], models.GetFunctionRequest()).body
            if current.state == "Failed" or current.last_update_status == "Failed":
                raise RuntimeError("Cloud function failed: " + str(current.state_reason))
            if current.state not in {None, "Active"} or current.last_update_status not in {None, "Successful"}:
                waiting.append(deployment)
        if waiting and time.monotonic() > deadline:
            raise TimeoutError("Cloud function preparation is still pending")
        pending = waiting
        if pending:
            time.sleep(5)
    return deployments


def normalized(value, replacements: tuple[str, ...]):
    """Compare JSON numerically, rebinding only the captured workspace roots."""
    if isinstance(value, str):
        for path in replacements:
            if path:
                value = value.replace(path, "${WORKSPACE}")
        if value.lstrip().startswith(("{", "[")):
            try:
                return normalized(json.loads(value), replacements)
            except ValueError:
                pass
        return value
    if isinstance(value, list):
        return [normalized(v, replacements) for v in value]
    if isinstance(value, dict):
        return {k: normalized(v, replacements) for k, v in value.items()}
    return value


def equivalent(actual, expected) -> bool:
    """Allow the capture's numerical tolerance, never different error or tensor shapes."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-9)
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equivalent(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(equivalent(a, b) for a, b in zip(actual, expected))
    return actual == expected


def execution_trace(receipt: dict) -> dict:
    """Expose measured client spans separately from the immutable source ATG."""
    return {"schema_version": 1, "request_id": receipt["uid"], "task": receipt["task"],
        "harness": receipt["harness"], "model": receipt["model"], "provider": receipt["provider"],
        "source": "real_cloud_tool_invocations_and_frozen_waits", "model_calls": 0,
        "business_passed": receipt["business_passed"], "replay_success": receipt["success"],
        "source_trace": str(Path(receipt["directory"]) / "trace.atg.json"),
        "spans": sorted([*receipt["invocation_spans"], *receipt["wait_spans"]], key=lambda s: s["start_ns"])}


def measure(row: dict, provider: str, deployment: dict, output: Path, *, skip_waits: bool = False) -> dict:
    """Replay the original ATG using run_node and real cloud tool invocations."""
    from atsuite.invoker import run_node
    from atsuite.runtime import RuntimeTarget

    folder = output / row["key"] / provider
    folder.mkdir(parents=True, exist_ok=False)
    uid = "cr-" + uuid.uuid4().hex
    graph = json.loads((Path(row["directory"]) / "trace.atg.json").read_text())
    spec = json.loads((Path(row["directory"]) / "replay.json").read_text())
    workspace_source = spec.get("workspace_source")
    if row["workload"] == "Filesystem" and not workspace_source:
        calls = [call for line in (Path(row["directory"]) / "llm-requests.jsonl").read_text().splitlines()
                 for call in json.loads(line)["frozen_output"]["calls"]]
        paths = [v for call in calls for k, value in call["args"].items()
                 if k in {"path", "paths", "source", "destination"}
                 for v in (value if isinstance(value, list) else [value])]
        roots = {p.split("/workspace", 1)[0] + "/workspace" for p in paths if "/workspace" in p}
        if len(roots) != 1:
            raise ValueError("Ambiguous captured workspace")
        workspace_source = roots.pop()
    target = RuntimeTarget(deployment["name"], "session" if provider in {"ali_agentrun", "aws_agentcore"} else "faas", deployment["endpoint"])
    runtime = create_runtime_adapter(provider, target.family)
    runtime.connect({"targets": {target.target_id: {"endpoint": target.endpoint, "family": target.family}}})
    if deployment.get("fc_signed"):
        from experiments.e3.cloud_v5_sign import bind
        bind(runtime, target, uid, provider)
    tools = {n["id"]: n for n in graph["nodes"] if n["type"] == "tool_use"}
    receipt = {**row, "provider": provider, "uid": uid, "started_epoch_s": time.time(), "success": False,
               "skip_waits": skip_waits, "model_calls": 0, "native_request_ids": [], "tool_responses": [],
               "invocation_spans": [], "wait_spans": []}
    lock = threading.Lock()
    session = None

    def invoke(name, arguments):
        start_ns, response = time.time_ns(), None
        try:
            response = runtime.invoke(InvocationRequest(target.target_id, name, arguments, uid,
                call_id=uuid.uuid4().hex, session=session, timeout=900, run_id=uid))
            return response
        finally:
            end_ns = time.time_ns()
            body = response.result if response is not None and isinstance(response.result, dict) else {}
            span = {"id": uuid.uuid4().hex, "kind": "tool", "name": arguments.get("name", name),
                "start_ns": start_ns, "end_ns": end_ns, "duration_s": (end_ns - start_ns) / 1e9,
                "status": response.status if response is not None else "error",
                "metadata": {"runtime_tool": name, "provider_request_id": response.provider_request_id if response else None,
                    "logical_state": body.get("logical_state"), "state_sync": body.get("state_sync"),
                    "lifecycle": name != "replay_tool"}}
            with lock:
                receipt["invocation_spans"].append(span)

    class CheckedRuntime:
        def open_session(self, target, requested_uid):
            assert requested_uid == uid
            return session

        def invoke(self, request):
            node = tools[int(request.call_id.split("_")[-2])]
            if node.get("metadata", {}).get("rejected_json_args"):
                from atsuite_sdk.response import ToolResponse
                raw = request.args["__atsuite_rejected_json__"]
                try:
                    json.loads(raw)
                except json.JSONDecodeError as exc:
                    if str(exc) != node["output"]["tool_error"]:
                        raise ValueError("Client argument rejection differs from capture") from exc
                    receipt.setdefault("client_rejections", []).append({"node_id": node["id"], "reason": str(exc)})
                    return ToolResponse(status="ok", result=node["output"], request_id=request.call_id,
                                        provider_metadata={"tool_executed":False})
                raise ValueError("Expected malformed JSON")
            started = time.time()
            response = invoke("replay_tool", {"name": request.tool_name, "arguments": request.args})
            ended = time.time()
            body = response.result
            record = {"node_id": node["id"], "tool": node["name"], "started_epoch_s": started,
                      "completed_epoch_s": ended, "response": response.to_dict()}
            with lock:
                receipt["tool_responses"].append(record)
                receipt["native_request_ids"].append(response.provider_request_id)
                write(folder / "progress.json", receipt)
            if response.status != "ok" or not isinstance(body, dict):
                raise RuntimeError("Cloud transport failed: " + response.error)
            captured_error = node.get("metadata", {}).get("captured_error")
            if spec.get("definition") and isinstance(node["output"], dict) and "tool_error" in node["output"]:
                captured_error = node["output"]["tool_error"]
            if captured_error:
                if body["status"] != "error":
                    raise ValueError("Captured tool error unexpectedly became success")
                expected_error = normalized(captured_error, (workspace_source,))
                if body["error"].splitlines()[0] != expected_error.splitlines()[0]:
                    raise ValueError("Captured tool error changed: " + body["error"].splitlines()[0])
                # Schema libraries format errors differently; the rejected call must still fail before execution.
                if "required property" in captured_error and body["logical_state"].get("tool_executed") is not False:
                    raise ValueError("Captured preexecution rejection executed the tool")
                record["captured_error_reproduced"] = True
            else:
                if body["status"] != "ok":
                    raise RuntimeError("Cloud tool failed: " + body.get("error", ""))
                actual = normalized(body["result"], ())
                expected = normalized(node["output"], (workspace_source,))
                if node["name"] == "get_file_info":
                    def stable_info(value):
                        return "\n".join(line for line in value.splitlines()
                                         if not line.startswith(("created:", "modified:", "accessed:")))
                    actual, expected = stable_info(actual), stable_info(expected)
                    record["comparison_excludes"] = ["created", "modified", "accessed"]
                if not equivalent(actual, expected):
                    write(folder / ("mismatch-" + str(node["id"]) + ".json"), {"actual": actual, "expected": expected})
                    raise ValueError("Frozen tool output differs: " + node["name"])
            return replace(response, status="ok", result=body.get("result"), error="")

    started = time.perf_counter()
    try:
        session = runtime.open_session(target, uid)
        receipt["session"] = {"provider_session_id": session.provider_session_id, **session.metadata}
        initialized = invoke("replay_initialize", {"task": row["key"]})
        receipt["initialize"] = initialized.to_dict()
        if not receipt["session"]["provider_session_id"]:
            receipt["session"]["provider_session_id"] = initialized.provider_metadata.get("session_id", "")
        if initialized.status != "ok" or initialized.result.get("initialized") is not True:
            raise RuntimeError("Cloud initialization failed: " + initialized.error)
        names = {n["name"] for n in tools.values()}
        resolved = SimpleNamespace(routes={name: SimpleNamespace(target_name=target.target_id, tool_name=name,
            tool_access=ToolAccess.from_values(spec["tool_bindings"][name]["domain"], spec["tool_bindings"][name]["access"])) for name in names},
            targets={target.target_id: SimpleNamespace(name=target.target_id, family=target.family,
                runtime=SimpleNamespace(timeout=900, to_dict=lambda: {}))},
            provider=SimpleNamespace(name=provider), family=target.family)
        waits = []

        def sleep_ms(milliseconds):
            start_ns = time.time_ns()
            with lock:
                waits.append(milliseconds)
            if not skip_waits:
                time.sleep(milliseconds / 1000)
            end_ns = time.time_ns()
            with lock:
                receipt["wait_spans"].append({"id": uuid.uuid4().hex, "kind": "wait", "name": "frozen_trace_wait",
                    "start_ns": start_ns, "end_ns": end_ns, "duration_s": (end_ns - start_ns) / 1e9,
                    "status": "ok", "metadata": {"requested_ms": milliseconds, "skipped": skip_waits}})

        trace = Trace.from_dict(graph)
        run_node(0, {}, set(), {n.node_id: n for n in trace.nodes}, sleep_ms, uid, set(), [0], None,
                 resolved, CheckedRuntime(), {target.target_id: target}, max_workers=4)
        expected_wait = row["D_llm_s"] + spec["measurement"]["customer_wait_s"]
        if not math.isclose(sum(waits) / 1000, expected_wait, abs_tol=1e-6):
            raise ValueError("ATG wait sum differs from frozen LLM/customer timings")
        receipt.update(replay_completed_epoch_s=time.time(), replay_latency_s=time.perf_counter() - started,
                       replay_wait_sum_s=sum(waits) / 1000)
        verification = invoke("replay_verify", {"task": row["key"]})
        receipt["verification"] = verification.to_dict()
        if verification.status != "ok" or verification.result.get("ok") is not True:
            raise ValueError("Final state validation failed: " + str(verification.result))
        receipt["success"] = True
    except Exception as exc:
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        receipt["completed_epoch_s"] = time.time()
        receipt["latency_s"] = time.perf_counter() - started
        try:
            receipt["release_receipts"] = runtime.cleanup_run(uid)
            if hasattr(runtime, "close"):
                runtime.close()
            if provider == "ali_fc":
                from atsuite.ali.oss import AliOSS
                AliOSS("wabber").deleteobj(target.target_id + "/" + uid + ".json")
                receipt["state_cleanup"] = {"snapshot_deleted": True, "delete_operations": 1}
            elif provider == "aws_lambda":
                from atsuite.aws.s3 import AWSS3
                AWSS3(deployment["state_bucket"], region=deployment["region"]).deleteobj(target.target_id + "/" + uid + ".json")
                receipt["state_cleanup"] = {"snapshot_deleted": True, "delete_operations": 1}
        except Exception as exc:
            receipt["release_error"] = {"type": type(exc).__name__, "message": str(exc)}
            receipt["success"] = False
        write(folder / "trace.json", execution_trace(receipt))
        write(folder / "result.json", receipt)
    return receipt


def run(output: Path, phase: str, concurrency: int) -> dict:
    """Bound cloud admission, stop a failing preflight and retain every native receipt."""
    selection = json.loads((output / "selection.json").read_text())
    deployments = json.loads((output / "deployments.json").read_text())
    rows = selection["rows"]
    if len(rows) != 420 or not all(r["business_passed"] is True and r["capture_complete"] is True for r in rows):
        raise ValueError("Cloud replay accepts only the 420 sealed successful, complete traces")
    if phase == "formal":
        checked = json.loads((output / "preflight/summary.json").read_text())
        if checked["planned"] != checked["completed"] or checked["passed"] != checked["planned"]:
            raise ValueError("All cloud preflight checks must pass before formal replay")
    if phase == "preflight":
        selected = []
        for model in MODELS:
            for workload in WORKLOADS:
                group = [r for r in rows if r["model"] == model and r["workload"] == workload]
                selected.append(max(group, key=lambda r: r["S_total_MiB"] if workload == "ScientificComputation" else r["tool_calls"]))
        rows = selected
    destination = output / phase
    destination.mkdir(exist_ok=False)
    outcomes = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = {pool.submit(measure, row, provider, deployments[row["workload"] + ":" + provider], destination,
                               skip_waits=phase == "preflight"): (row, provider) for row in rows for provider in PROVIDERS}
        for job in as_completed(pending):
            result = job.result()
            outcomes.append(result)
            print(json.dumps({k: result.get(k) for k in ("key", "provider", "success", "latency_s", "error")}), flush=True)
            write(destination / "status.json", {"completed": len(outcomes), "planned": len(rows) * 2,
                                                "passed": sum(r["success"] for r in outcomes)})
            if not result["success"]:
                for future in pending:
                    future.cancel()
                break
    outcomes = [json.loads(p.read_text()) for p in destination.glob("*/*/result.json")]
    summary = {"planned": len(rows) * 2, "completed": len(outcomes), "passed": sum(r["success"] for r in outcomes),
               "skip_waits": phase == "preflight", "model_calls": 0}
    write(destination / "summary.json", summary)
    return summary


def main() -> None:
    """Run one explicit experiment phase; no implicit model or retry calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "compact", "deploy", "preflight", "formal"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/e3-codex-cloud-success-20261109")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    if args.action == "prepare":
        result = prepare(args.output)
    elif args.action == "compact":
        image = args.output / "compact-image"
        shutil.copytree(args.output / "image", image, ignore=shutil.ignore_patterns("scientific"), copy_function=os.link)
        compact_inputs(image / "replay")
        shutil.copyfile(ROOT / "experiments/e3/cloud_replay_tools.py", image / "cloud_replay_tools.py")
        shutil.copyfile(ROOT / "atsuite_sdk/state.py", image / "atsuite_sdk/state.py")
        result = {"compact_image": str(image)}
    elif args.action == "deploy":
        result = deploy(args.output)
    else:
        result = run(args.output, args.action, args.concurrency)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
