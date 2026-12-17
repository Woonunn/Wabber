"""Record and locally verify expansion requests, without a cloud backend."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
import json
import itertools
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from experiments.e3 import capture_expansion as pilot
from experiments.e3.expand_workloads import ROOT, write
from experiments.e3.manifest import digest

PLAN = ROOT / "traces/datasets/workload-expansion-v3/plan.json"
PREVIOUS = ROOT / "results/e3-workload-expansion-pilot-v2"
BANK = ROOT / "traces/direct-chat/deepseek-v4.1-flash/workload-expansion-v3"
RAW = BANK / "recordings"
WS = "${WORKSPACE}"
PREFIX = re.compile(r"/tmp/wab-exp-[^/\s]+/atsuite-service/[^/\s]+/workspace")
LIMIT_CNY = 50


def read(path):
    return json.loads(path.read_text())


def portable(value, old, new):
    if isinstance(value, str):
        return value.replace(old, new) if old else value
    if isinstance(value, (list, tuple)):
        return [portable(x, old, new) for x in value]
    if isinstance(value, dict):
        return {k: portable(v, old, new) for k, v in value.items()}
    return value


def trace_arguments(tool):
    """Carry the original text when the agent itself rejected malformed JSON before calling a tool."""
    try:
        value = json.loads(tool["args"])
    except json.JSONDecodeError as exc:
        if tool.get("result") != {"tool_error": str(exc)}:
            raise
        return {"__atsuite_rejected_json__": tool["args"]}
    if not isinstance(value, dict):
        if tool.get("result") != {"tool_error": "Invalid tool or arguments"}:
            raise ValueError("Unexpected non-object tool arguments")
        return {"__atsuite_rejected_json__": tool["args"]}
    return value


def make_graph(case, source):
    """Export known turn boundaries only. Ambiguous history gets a functional-only graph."""
    from experiments.e3.convert_codex_traces import validate_atg

    receipts = [read(f) for f in sorted(source.glob("api-*.json"))]
    outcome = read(source / "result.json")
    tools = read(source / "tools.json")
    native = all("response" in a for a in receipts) and bool(receipts)
    turns = [i for i, a in enumerate(receipts) if a["finish_reason"] == "tool_calls"]
    exact = native or len(turns) == len(tools) or len(turns) == 1
    if native:
        expected = [
            (i, c["id"], c["function"]["name"], c["function"]["arguments"])
            for i, a in enumerate(receipts)
            for c in a["response"]["choices"][0]["message"].get("tool_calls", []) or []
        ]
        assert expected == [
            (t["turn"], t["call_id"], t["name"], t["args"]) for t in tools
        ]
        assign = [t["turn"] for t in tools]
    elif exact:
        assign = turns if len(turns) == len(tools) else turns * len(tools)
    else:
        assign = []
    old = ""
    if case.startswith("exp-fs-"):
        # Some rejected calls name the parent. Infer the root from the other accepted paths.
        if native:
            prompt = receipts[0]["request"]["messages"][1]["content"]
            workspace = prompt.split("\nWorkspace: ")[-1].removesuffix(
                ". Use only text/filesystem tools."
            )
            assert PREFIX.fullmatch(workspace)
            old = workspace
        else:
            paths = {m.group() for t in tools for m in PREFIX.finditer(t["args"])}
            assert len(paths) == 1, paths
            old = paths.pop()
    nodes = []

    def add(kind, name, ms=0, output=None, args=None, **meta):
        index = len(nodes)
        if nodes:
            params = (
                {"input": {"__atsuite_json_args__": args}} if args is not None else {}
            )
            nodes[-1]["edge_to"] = [{"id": index, "interval": 0, "params": params}]
        nodes.append(
            {
                "id": index,
                "name": name,
                "type": kind,
                "time": ms,
                "output": output,
                "metadata": meta,
                "edge_to": [],
            }
        )

    def add_tool(t):
        args = trace_arguments(t)
        if old:
            for field in ("path", "paths", "source", "destination"):
                if field in args:
                    # The MCP server must reject the original parent path on every replay.
                    v = args[field]

                    def target(path):
                        if path == str(Path(old).parent):
                            return WS + "/.."
                        return portable(path, old, WS)

                    args[field] = (
                        [target(p) for p in v] if isinstance(v, list) else target(v)
                    )
        add(
            "tool_use",
            t["name"],
            (t.get("ended_ns", 0) - t.get("started_ns", 0)) / 1e6,
            portable(t.get("result"), old, WS),
            args,
            logical_state=t["logical_state"],
            call_id=t.get("call_id"),
            turn=t.get("turn"),
            rejected_json_args=args == {"__atsuite_rejected_json__": t["args"]},
        )

    add("start", "start")
    for i, a in enumerate(receipts):
        add(
            "llm",
            "deepseek-flash",
            a["D_s"] * 1000,
            output=portable(a["response"]["choices"][0]["message"], old, WS)
            if native
            else None,
            response_id=a["response_id"],
            turn=i,
        )
        if exact:
            for turn, t in zip(assign, tools):
                if turn == i:
                    add_tool(t)
    if not exact:
        for t in tools:
            add_tool(t)
    add("end", "end", output=outcome["answer"])
    graph = {
        "schema_version": 1,
        "format": "atsuite-atg-v1",
        "name": case,
        "discription": "Sequential direct tool agent",
        "deploy_config": "",
        "binding": {"workspace": WS, "argument_encoding": "__atsuite_json_args__"},
        "nodes": nodes,
        "measurement": {
            "candidate_D_s": sum(a["D_s"] for a in receipts),
            "candidate_api_calls": len(receipts),
            "tool_calls": len(tools),
            "customer_wait_s": 0,
            "llm_segments": len(receipts),
            "exact_wait_placement": exact,
            "original_tool_outputs": native,
            "functional_only": not exact,
        },
    }
    assert len(receipts) == outcome["llm_calls"] and len(tools) == outcome["tool_calls"]
    validate_atg(graph)
    return graph, old


def pack_inputs(task, dest):
    """Store request data next to each graph so the bank can move to another machine."""
    task = dict(task)
    if task["workload"] == "Filesystem":
        shutil.copytree(task["input_dir"], dest / "inputs")
        shutil.copyfile(
            Path(task["verify"]).with_name("reference.json"), dest / "reference.json"
        )
        task.update(input_dir="inputs", verify="reference.json")
    elif task["workload"] == "ScientificComputation":
        d = dict(task["definition"])
        verify = dict(d["verification"])
        src = Path(verify["input_npz"])
        (dest / "inputs").mkdir()
        shutil.copyfile(src, dest / "inputs" / src.name)
        verify["input_npz"] = "inputs/" + src.name
        d["verification"] = verify
        task["definition"] = d
    elif task["workload"] == "AgentBenchDB":
        shutil.copyfile(task["database"], dest / "task.sqlite")
        task["database"] = "task.sqlite"
    return task


def local_task(spec, dest):
    task = dict(spec["definition"])
    if task["workload"] == "Filesystem":
        task.update(
            input_dir=str(dest / task["input_dir"]), verify=str(dest / task["verify"])
        )
    elif task["workload"] == "AgentBenchDB":
        task["database"] = str(dest / task["database"])
    elif task["workload"] == "ScientificComputation":
        d = dict(task["definition"])
        v = dict(d["verification"])
        v["input_npz"] = str(dest / v["input_npz"])
        d["verification"] = v
        task["definition"] = d
    return task


def stable(value, name):
    if name == "get_file_info" and isinstance(value, str):
        return "\n".join(
            l
            for l in value.splitlines()
            if not l.startswith(("created:", "modified:", "accessed:"))
        )
    return value


async def replay(dest, rebuild):
    from atsuite.invoker import run_node
    from atsuite.runtime import RuntimeSession, RuntimeTarget
    from atsuite.scheduler import ToolAccess
    from atsuite_sdk.response import ToolResponse
    from atsuite_sdk.state import get_state_runtime
    from atsuite_sdk.workflow import Trace
    from atsuite_sdk.abstract import registry
    from experiments.e3.cloud_replay import equivalent

    spec = read(dest / "replay.json")
    graph = read(dest / "trace.atg.json")
    task = local_task(spec, dest)
    case = task["id"]
    runtime = get_state_runtime()
    ws = runtime.session_dir(case)
    ws.mkdir(parents=True, exist_ok=False)
    assert runtime.runtime == "mcp"
    actual = []
    waits = []
    async with AsyncExitStack() as stack:
        defs, _, won = await pilot.setup_tools(task, ws, stack)
        definitions = {d["name"]: d for d in defs}
        bindings = {
            n: {
                "tool": n,
                "domain": task["workload"].lower(),
                "access": registry.functions[n].access,
            }
            for n in definitions
        }

        class Local:
            def open_session(self, target, uid):
                return RuntimeSession(uid, target.target_id)

            def invoke(self, request):
                index = int(request.call_id.split("_")[-2])
                node = graph["nodes"][index]
                name = node["name"]
                args = dict(request.args)
                assert args.pop("uid") == case
                args = portable(args, WS, str(ws))
                result, state = pilot.execute_tool(
                    runtime,
                    definitions,
                    name,
                    args["__atsuite_rejected_json__"]
                    if node["metadata"].get("rejected_json_args", False)
                    else json.dumps(args),
                    case,
                )
                result = portable(result, str(ws), WS)
                if name == "list_allowed_directories" or isinstance(result, dict):
                    result = portable(result, str(ws.parent), WS + "/..")
                if rebuild:
                    node["output"] = result
                    node["metadata"]["output_provenance"] = (
                        "reconstructed by local execution"
                    )
                else:
                    assert equivalent(
                        stable(result, name), stable(node["output"], name)
                    ), (
                        f"Output mismatch at node {index}: {name}: {str(result)[:240]} expected {str(node['output'])[:240]}"
                    )
                assert state.get("complete")
                actual.append({"name": name, "args": json.dumps(args), "node": index})
                return ToolResponse(result=result)

        target = SimpleNamespace(
            name="tools",
            family="mcp",
            runtime=SimpleNamespace(to_dict=lambda: {}, timeout=240),
        )
        resolved = SimpleNamespace(
            family="mcp",
            provider=SimpleNamespace(name="local"),
            targets={"tools": target},
            routes={
                n: SimpleNamespace(
                    target_name="tools",
                    tool_name=n,
                    tool_access=ToolAccess.from_values(b["domain"], b["access"]),
                )
                for n, b in bindings.items()
            },
        )
        trace = Trace.from_dict(graph)
        await asyncio.to_thread(
            run_node,
            0,
            {},
            set(),
            {n.node_id: n for n in trace.nodes},
            waits.append,
            case,
            set(),
            [0],
            None,
            resolved,
            Local(),
            {"tools": RuntimeTarget("tools", "mcp", "local")},
            max_workers=1,
        )
        assert [t["node"] for t in actual] == [
            n["id"] for n in graph["nodes"] if n["type"] == "tool_use"
        ]
        assert math.isclose(
            sum(waits) / 1000, graph["measurement"]["candidate_D_s"], abs_tol=1e-7
        )
        try:
            passed = pilot.grade(task, ws, graph["nodes"][-1]["output"], actual, won)
        except (ValueError, KeyError, StopIteration) as exc:
            if spec["original_business_passed"] or not (
                spec.get("source_error") or ""
            ).startswith(type(exc).__name__ + ":"):
                raise
            passed = False
        assert bool(passed) == spec["original_business_passed"], (
            "Business verification differs"
        )
        if rebuild:
            write(dest / "trace.atg.json", graph)
        spec["tool_bindings"] = bindings
        write(dest / "replay.json", spec)
        write(
            dest / ("reconstruction.json" if rebuild else "verification.json"),
            {
                "business_passed": passed,
                "executed_tools": len(actual),
                "model_calls": 0,
                "wait_seconds_verified": sum(waits) / 1000,
                "tool_outputs_checked": not rebuild,
                "trace_sha256": digest(dest / "trace.atg.json"),
                "replay_sha256": digest(dest / "replay.json"),
            },
        )


def isolated(action, case, dest):
    with tempfile.TemporaryDirectory(prefix="wab-exp-") as tmp:
        env = {
            **os.environ,
            "ATSUITE_RUNTIME": "mcp",
            "PROVIDER": "",
            "ATSUITE_SESSION_ROOT": tmp,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        process = subprocess.run(
            [sys.executable, "-m", __spec__.name, action, case, "--dest", str(dest)],
            env=env,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if process.returncode:
            raise RuntimeError(process.stdout[-3200:])


def export(task, source, *, bank=BANK):
    case = task["id"]
    dest = bank / "captures" / case
    if (dest / "verification.json").exists():
        return
    with tempfile.TemporaryDirectory(dir=bank / "staging", prefix=case + "-") as temp:
        tmp = Path(temp)
        graph, old = make_graph(case, source)
        result = read(source / "result.json")
        review = source / "review.json"
        if review.exists():
            v = read(review)
            assert v["original_sha256"] == digest(source / "result.json")
            passed = v["pass"]
        else:
            passed = result["pass"]
        write(tmp / "trace.atg.json", graph)
        write(
            tmp / "replay.json",
            {
                "schema_version": 1,
                "format": "atsuite-atg-v1",
                "task": case,
                "workload": task["workload"],
                "harness": "direct-chat-tools-v1",
                "model": pilot.MODEL,
                "trace": "trace.atg.json",
                "definition": pack_inputs(task, tmp),
                "workspace_source": old,
                "original_business_passed": passed,
                "source_error": result.get("error"),
                "source_result_sha256": digest(source / "result.json"),
                "source_tools_sha256": digest(source / "tools.json"),
                "measurement": graph["measurement"],
                "cloud_execution_verified": False,
            },
        )
        if not graph["measurement"]["original_tool_outputs"]:
            isolated("reconstruct", case, tmp)
        isolated("verify", case, tmp)
        tmp.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["history", "new", "reconstruct", "verify", "capture", "index", "seal"],
    )
    parser.add_argument("case", nargs="?")
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action in {"verify", "reconstruct"}:
        asyncio.run(replay(args.dest, args.action == "reconstruct"))
        return
    assert digest(PLAN) == read(PLAN.with_name("seal.json"))["plan_sha256"]
    plan = read(PLAN)
    ids = set(plan["added_ids"])
    tasks = {t["id"]: t for t in plan["tasks"] if t["id"] in ids}
    prior = {r["id"] for r in read(PREVIOUS / "summary.json")["cases"] if r["passed"]}
    assert len(prior) == 135 and prior <= tasks.keys() and len(tasks) == 567
    if args.action == "capture":
        pilot.RUN = RAW
        pilot.REVISION = "v2"
        pilot.LIMIT = LIMIT_CNY * 1_000_000
        asyncio.run(pilot.capture(tasks[args.case], full=True))
        return
    for name in ("captures", "staging", "recordings", "errors"):
        (BANK / name).mkdir(parents=True, exist_ok=True)
    if args.action == "seal":
        index(tasks, plan, prior)
        seal(plan, tasks, prior)
        return
    if args.action == "index":
        index(tasks, plan, prior)
        return
    if args.action == "history":
        cases = sorted(prior)
    else:
        assert all(
            (BANK / "captures" / i / "verification.json").exists() for i in prior
        )
        groups = [
            sorted(k for k in tasks.keys() - prior if tasks[k]["family"] == family)
            for family in sorted({t["family"] for t in tasks.values()})
        ]
        cases = [
            case for batch in itertools.zip_longest(*groups) for case in batch if case
        ]
    if args.case:
        assert args.case in cases
        cases = [args.case]

    def process(case):
        err = BANK / "errors" / (case + ".txt")
        try:
            if args.action == "history":
                source = next(
                    p
                    for p in (pilot.FIRST_RUN / case, PREVIOUS / case)
                    if (p / "result.json").is_file()
                )
            else:
                source = RAW / case
                if not source.exists():
                    isolated("capture", case, source)
            export(tasks[case], source)
            err.unlink(missing_ok=True)
        except Exception as exc:
            err.write_text(str(exc))

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(process, cases))
    index(tasks, plan, prior)


def index(tasks, plan, prior):
    rows = []
    for case in tasks:
        dest = BANK / "captures" / case
        if not (dest / "verification.json").is_file():
            continue
        result = read(dest / "verification.json")
        spec = read(dest / "replay.json")
        assert (
            digest(dest / "trace.atg.json") == result["trace_sha256"]
            and digest(dest / "replay.json") == result["replay_sha256"]
        )
        rows.append(
            {
                "id": case,
                "directory": "captures/" + case,
                "source": "history" if case in prior else "new",
                "workload": spec["workload"],
                "exact_wait_placement": spec["measurement"]["exact_wait_placement"],
                **result,
            }
        )
    write(
        BANK / "manifest.json",
        {
            "dataset": "workload-expansion-v3",
            "plan_sha256": digest(PLAN),
            "historical_base": 203,
            "verified": len(rows),
            "passed": sum(r["business_passed"] for r in rows),
            "pending": [i for i in tasks if i not in {r["id"] for r in rows}],
            "cloud_candidates": [
                r["id"]
                for r in rows
                if r["business_passed"] and r["exact_wait_placement"]
            ],
            "cases": rows,
        },
    )


def seal_native(raw, dest, graph, trace_tools, row, spec):
    tools = read(raw / "tools.json")
    receipts = sorted(raw.glob("api-*.json"))
    assert len(receipts) == graph["measurement"]["candidate_api_calls"] and receipts
    assert len(tools) == len(trace_tools) == row["executed_tools"]
    events = raw / "tool-events.jsonl"
    assert tools == (
        [json.loads(l) for l in events.read_text().splitlines()]
        if events.exists()
        else []
    )
    history = None
    with (dest / "llm-requests.jsonl").open("w") as out:
        for turn, file in enumerate(receipts):
            a = read(file)
            req = a["request"]
            msg = a["response"]["choices"][0]["message"]
            assert req["model"] == pilot.MODEL and a["model"] == pilot.MODEL
            if history is not None:
                assert req["messages"] == history
            sent = {
                k: v
                for k, v in msg.items()
                if k in {"role", "content", "reasoning_content", "tool_calls"}
                and v is not None
            }
            actions = [t for t in tools if t["turn"] == turn]
            history = [
                *req["messages"],
                sent,
                *[
                    {
                        "role": "tool",
                        "tool_call_id": t["call_id"],
                        "content": json.dumps(t["result"], ensure_ascii=False)[:36000],
                    }
                    for t in actions
                ],
            ]
            out.write(
                json.dumps(
                    {
                        "round": turn,
                        "duration_s": a["D_s"],
                        "response_id": a["response_id"],
                        "frozen_output": {
                            "calls": [
                                {
                                    "name": t["name"],
                                    "args": trace_arguments(t),
                                    "native_arguments": t["args"],
                                    "call_id": t["call_id"],
                                    "native_output": t["result"],
                                }
                                for t in actions
                            ],
                            "message": msg,
                        },
                        "raw": os.path.relpath(file, dest),
                        "sha256": digest(file),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    assert spec["measurement"]["original_tool_outputs"] and row["exact_wait_placement"]


def seal(plan, tasks, prior):
    """Publish separately the business-clean dataset, exact replay selection and failed evidence."""
    from collections import Counter
    from contextlib import closing
    import sqlite3
    from experiments.e3.expand_workloads import manifest

    bank = read(BANK / "manifest.json")
    if bank["pending"]:
        raise ValueError("Complete the per-request verification before sealing")
    base_dir = ROOT / "traces/codex/deepseek-v4.1-flash/combined-203-v1/2026-11-09"
    base_rows = [
        json.loads(l) for l in (base_dir / "attempts.jsonl").read_text().splitlines()
    ]
    assert {r["task"] for r in base_rows} == {
        t["id"] for t in plan["tasks"]
    } - tasks.keys()
    eligible = []
    for row in base_rows:
        path = base_dir / row["directory"]
        assert (
            row["passed"]
            and row["capture_complete"]
            and (path / "replay.json").is_file()
        )
        eligible.append(
            {
                "id": row["task"],
                "workload": row["workload"],
                "directory": os.path.relpath(path, BANK),
                "trace_sha256": digest(path / "trace.atg.json"),
                "source": "archived",
            }
        )
    excluded = []
    for row in bank["cases"]:
        case = row["id"]
        dest = BANK / row["directory"]
        spec = read(dest / "replay.json")
        task = spec["definition"]
        if task["workload"] == "Filesystem":
            assert manifest(dest / "inputs") == task["input_sha256"]
            assert digest(dest / "reference.json") == task["reference_sha256"]
        elif task["workload"] == "ScientificComputation":
            data = task["definition"]
            assert (
                digest(dest / data["verification"]["input_npz"])
                == data["readiness"]["inputs"]["files"][0]["sha256"]
            )
        elif task["workload"] == "AgentBenchDB":
            assert digest(dest / task["database"]) == task["database_sha256"]
        graph = read(dest / "trace.atg.json")
        trace_tools = [n for n in graph["nodes"] if n["type"] == "tool_use"]
        if case not in prior:
            raw = RAW / case
            seal_native(raw, dest, graph, trace_tools, row, spec)
        if not row["business_passed"]:
            excluded.append(case)
        elif row["exact_wait_placement"]:
            eligible.append(
                {
                    k: row[k]
                    for k in ("id", "workload", "directory", "trace_sha256", "source")
                }
            )
    with closing(sqlite3.connect(pilot.FIRST_RUN / "budget.sqlite")) as db:
        total, confirmed, cost = db.execute(
            "SELECT count(*),count(usage),sum(hold) FROM calls"
        ).fetchone()
    assert total == confirmed and cost <= LIMIT_CNY * 1_000_000
    kept = [t for t in plan["tasks"] if t["id"] not in excluded]
    added = [t for t in kept if t["id"] in tasks]
    revised = PLAN.parent.with_name("workload-expansion-v4")
    revised.mkdir(exist_ok=True)
    updated = {
        **plan,
        "dataset_revision": revised.name,
        "tasks": kept,
        "added_ids": [t["id"] for t in added],
        "added_counts": dict(Counter(t["workload"] for t in added)),
        "counts": dict(Counter(t["workload"] for t in kept)),
    }
    if (revised / "plan.json").exists():
        assert read(revised / "plan.json") == updated
    write(revised / "plan.json", updated)
    write(
        revised / "seal.json",
        {
            "plan_sha256": digest(revised / "plan.json"),
            "parent_plan_sha256": digest(PLAN),
        },
    )
    catalog_path = ROOT / "traces/catalog.json"
    catalog = read(catalog_path)
    entry = {
        "id": revised.name,
        "directory": "datasets/" + revised.name,
        "counts": updated["counts"],
        "passed_only": True,
    }
    matches = [d for d in catalog["datasets"] if d["id"] == revised.name]
    if not matches:
        catalog["datasets"].append(entry)
        temp = catalog_path.with_suffix(".expansion.tmp")
        write(temp, catalog)
        temp.replace(catalog_path)
    else:
        assert matches == [entry]
    write(
        BANK / "replay-selection.json",
        {
            "dataset": revised.name,
            "plan_sha256": digest(revised / "plan.json"),
            "eligible_count": len(eligible),
            "cases": eligible,
            "excluded_failed": sorted(excluded),
            "functional_only": [
                r["id"]
                for r in bank["cases"]
                if r["business_passed"] and not r["exact_wait_placement"]
            ],
            "model_api_calls_cumulative": total,
            "upper_cny_cumulative": cost / 1e6,
            "cloud_runs_this_batch": 0,
        },
    )


if __name__ == "__main__":
    main()
