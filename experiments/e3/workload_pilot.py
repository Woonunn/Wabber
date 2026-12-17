"""Predeclare and measure eight Retail and eight PaperSearch agent tasks."""

import argparse
import ast
import asyncio
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
import urllib.request
from collections import Counter
from pathlib import Path
from string import Template

from dotenv import load_dotenv

from atsuite.tracing import TraceCollector
from atsuite.tracing.core import json_value
from benchmarks.DataSciBench.langgraph_agent.model_client import create_model_client
from benchmarks.DataSciBench.langgraph_agent.trace_recorder import TraceRecorder
from experiments.e3.agent import build_graph
from experiments.e3.capture_model import write
from experiments.e3.manifest import digest
from experiments.e3.pilot_tools import register_tools, source_imports
from experiments.e3.pilot_model import RetailModel
from experiments.e3.plot_state_vs_llm import state_totals

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/e3-workload-pilot"
RETAIL_IDS = ["0", "2", "3", "16", "17", "22", "24", "40"]
TOPICS = [
    ("protein folding", "AlphaFold"),
    ("single cell gene expression", "Transformer"),
    ("cancer genomics deep learning", "neural"),
    ("drug discovery graph neural networks", "graph"),
]


def read_json(path: Path):
    """Read an experiment JSON artifact."""
    return json.loads(path.read_text())


def prepare() -> None:
    """Freeze task inputs and selection before any candidate model executions."""
    OUTPUT.mkdir(exist_ok=True)
    if (OUTPUT / "plan.json").exists():
        raise FileExistsError("Pilot plan already exists; reuse its sealed selection")
    data = OUTPUT / "sources/tau2-bench/data/tau2/domains/retail"
    official = {t["id"]: t for t in read_json(data / "tasks.json")}
    tasks = [{"id": "retail-" + identity, "workload": "Retail", "official_task": official[identity],
              "origin": "unmodified official task; predeclared action-diverse convenience sample"}
             for identity in RETAIL_IDS]
    url = "https://raw.githubusercontent.com/Accenture/mcp-bench/main/tasks/mcpbench_tasks_single_runner_format.json"
    destination = OUTPUT / "sources/mcpbench-single-tasks.json"
    with urllib.request.urlopen(url, timeout=30) as response:
        destination.write_bytes(response.read())
    upstream = next(s for s in read_json(destination)["server_tasks"] if s["server_name"] == "Paper Search")
    for family, parent in enumerate(upstream["tasks"]):
        for number, (topic, keyword) in enumerate(TOPICS):
            prompt = (
                f"Research {topic}. As-of date: 2026-11-07. Search arXiv and PubMed for this topic, "
                "requesting 5 results from each. Deduplicate titles and compare four relevant papers using actual "
                "returned metadata. If a source fails or has insufficient results, try a refined query and then "
                "search_semantic or search_crossref; report the actual sources and failures. Download and read "
                "two relevant arXiv papers in downloads/ to ground your analysis in full text. Do not fabricate "
                "unavailable papers, PDFs or full-text evidence. "
                + (
                    "For each selected paper report its algorithm, dataset, metric and conclusion; mark missing "
                    "information explicitly. Cross-check shared findings across sources. "
                    if family == 0 else
                    f"Count case-insensitive occurrences of '{keyword}' in each read full text, compare evidence "
                    "across the selected papers, and explain any title/source duplicates. "
                )
                + "Submit answer as an object with papers (four objects with title, paper_id, source, findings), "
                "full_text_paper_ids (two IDs), comparison, and limitations. Search results are live and can be "
                "older than the as-of date; report their actual publication dates."
            )
            tasks.append({"id": f"paper-{family}-{number}", "workload": "PaperSearch", "prompt": prompt,
                          "origin": "derived pilot task, not an official MCP-Bench score",
                          "parent_task_id": parent["task_id"], "parent_description": parent["task_description"],
                          "derivation": "topic and output scope varied; arXiv/PubMed first with explicit fallbacks; "
                          "four metadata records and two full texts; no rolling recency filter",
                          "topic": topic, "keyword": keyword, "family": family})
    index = read_json(ROOT / "results/e3-three-workloads/capture-index.json")
    reference = index["captures"][0]["actual_agent_config"]
    commits = {name: subprocess.check_output(["git", "rev-parse", "HEAD"],
                cwd=OUTPUT / "sources" / name, text=True).strip()
               for name in ("tau2-bench", "paper-search-mcp")}
    dependencies = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions(path=[str(OUTPUT / "deps")])}
    plan = {"schema": 1, "tasks": tasks, "agent": reference, "local_dependencies": dependencies,
            "max_iterations": 40, "session_timeout_s": 900, "concurrency": 2,
            "paper_concurrency": 1,
            "attempts_per_task": 1, "source_commits": commits,
            "retail_user_model": reference["model"],
            "D": "sum of agent live_official_api LLM durations; user simulator measured separately",
            "S": "existing SDK logical state observer; cumulative object and session-file reads+writes",
            "selection": "eight distinct official Retail scenarios; two PaperSearch families x four topics; "
            "selected before candidate measurements; retain failures, no feedback repairs",
            "retail_validation": "entire final DB compared with strict official-tool golden replay; "
            "not the complete official dialogue/policy score",
            "paper_validation": "four titles grounded in actual metadata and two observed nonempty PDF reads; "
            "qualitative findings not independently graded",
            "runtime": "fresh process per task; local SDK MCP Session semantics; real upstream functions; "
            "no cloud deployment and no simulated external-service responses"}
    write(OUTPUT / "plan.json", plan)
    files = [OUTPUT / "plan.json", destination, *data.rglob("*.json"), data / "policy.md",
             ROOT / "experiments/e3/workload_pilot.py", ROOT / "experiments/e3/pilot_tools.py",
             ROOT / "experiments/e3/pilot_model.py",
             ROOT / "atsuite_sdk/state.py", ROOT / "atsuite_sdk/abstract.py",
             ROOT / "benchmarks/DataSciBench/langgraph_agent/model_client.py"]
    files += list((OUTPUT / "sources/tau2-bench/src/tau2").rglob("*.py"))
    files += list((OUTPUT / "sources/paper-search-mcp/paper_search_mcp").rglob("*.py"))
    write(OUTPUT / "seal.json", {"files": {str(p): digest(p) for p in sorted(set(files))}})
    print(json.dumps({"frozen": len(tasks), "commits": commits}))


def verify_seal() -> None:
    """Reject changed task inputs, measurement code or upstream tool implementations."""
    for filename, expected in read_json(OUTPUT / "seal.json")["files"].items():
        if digest(Path(filename)) != expected:
            raise ValueError("Sealed input changed: " + filename)


def retail_guidelines() -> str:
    """Read the upstream text-user scaffold without importing the voice harness."""
    path = OUTPUT / "sources/tau2-bench/src/tau2/user/guidelines.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_TEXT_PLAIN" for t in node.targets):
            return Template(ast.literal_eval(node.value.args[0])).substitute(language_directive="").replace(
                "<PERSONA_GUIDELINES>", "")
    raise ValueError("Official text user scaffold missing")


class PilotTools:
    """Execute actual backend tools and retain SDK observations separately from dialogue."""

    def __init__(self, recorder, collector, user_model=None, user_messages=None):
        self.recorder, self.collector = recorder, collector
        self.user_model, self.user_messages = user_model, user_messages
        self.calls = []
        self.user_stopped = False

    async def speak(self, message: str) -> dict:
        """Run a user turn without charging simulator calls to the agent's D or S."""
        if self.user_stopped:
            return {"message": "###STOP###"}
        self.user_messages.append({"role": "user", "content": message})
        decision = await self.user_model.decide("USER", len(self.user_messages), self.user_messages)
        reply = decision["answer"]["message"]
        if not isinstance(reply, str):
            raise ValueError("User simulator returned a non-string message")
        self.user_messages.append({"role": "assistant", "content": reply})
        self.user_stopped = reply.strip() in {"###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###"}
        self.recorder.emit("user_dialogue", agent_message=message, user_message=reply)
        return {"message": reply}

    async def call(self, name, args, key, wave=None):
        """Use one resident toolkit; the SDK records logical reads/writes without restoring state."""
        if name == "speak_to_user":
            return await self.speak(args["message"])
        from atsuite_sdk.abstract import registry
        from atsuite_sdk.state import get_state_runtime

        span = key
        self.collector.start(span, "tool", name, inputs=args)
        started = time.perf_counter()
        def execute():
            error, result = None, None
            runtime = get_state_runtime()
            runtime.reset_logical_state()
            try:
                from jsonschema import validate

                tool = registry.functions[name]
                if any(k == "uid" or k.startswith("__atsuite_") for k in args):
                    raise ValueError("Agent cannot override the session")
                validate(args, tool.parameters_schema)
                result = tool.execute_from_dict({**args, "uid": self.recorder.request_id})
            except Exception as exc:
                error = exc
                result = {"tool_error": type(exc).__name__ + ": " + str(exc)[:1500]}
            logical = runtime.get_logical_state()
            if not logical and error is not None:
                logical = {"complete": True, "accesses": [], "scope": "rejected before tool execution"}
            return result, error, logical

        result, error, logical = await asyncio.to_thread(execute)
        self.collector.end(span, result, error=error)
        if not logical.get("complete"):
            raise RuntimeError("Incomplete logical state observation: " + str(logical))
        self.collector.observe_runtime(span, {"result": result, "provider_metadata": {"logical_state": logical}})
        event = self.recorder.emit("tool", key=key, tool_name=name, args=args, result=result,
                                   duration_s=time.perf_counter() - started, logical_state=logical,
                                   error=str(error) if error else None)
        self.calls.append(event)
        print(json.dumps({"task": self.recorder.request_id, "tool": name, "error": bool(error)}), flush=True)
        return result


def validate_retail(task: dict, state) -> dict:
    """Compare complete DB states; never suppress invalid golden actions."""
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.tools import RetailTools

    official = task["official_task"]
    if official.get("initial_state") is not None:
        raise ValueError("This pilot requires tasks with default initial state")
    gold = RetailTools(RetailDB.load(str(OUTPUT / "sources/tau2-bench/data/tau2/domains/retail/db.json")))
    for action in official["evaluation_criteria"].get("actions", []):
        function = gold.tools[action["name"]]
        if getattr(function, "__mutates_state__", False):
            function(**action["arguments"])
    actual, expected = state.db, gold.db.model_dump(mode="json")
    return {"ok": actual == expected, "basis": "full DB equality after strict official mutator replay",
            "changed_top_level": [k for k in expected if actual[k] != expected[k]],
            "full_official_score": False}


def validate_papers(answer: dict, calls: list[dict]) -> dict:
    """Check observed evidence without pretending to grade research conclusions."""
    metadata = [paper for c in calls if c["tool_name"].startswith("search_") and isinstance(c["result"], list)
                for paper in c["result"] if isinstance(paper, dict)]
    titles = {str(p.get("title", "")).strip().casefold() for p in metadata}
    papers = answer.get("papers", [])
    observed_reads = {c["args"]["paper_id"] for c in calls
                      if c["tool_name"].startswith("read_") and isinstance(c["result"], str)
                      and len(c["result"].strip()) >= 200 and not c["error"]}
    reported_ids = answer.get("full_text_paper_ids", [])
    grounded = (isinstance(papers, list) and len(papers) == 4 and all(
        isinstance(p, dict) and str(p.get("title", "")).strip().casefold() in titles for p in papers))
    grounded = grounded and len({str(p.get("title", "")).strip().casefold() for p in papers}) == 4
    full_text = (isinstance(reported_ids, list) and len(set(reported_ids)) >= 2
                 and set(reported_ids) <= observed_reads)
    return {"ok": bool(grounded and full_text), "metadata_grounded": bool(grounded),
            "full_text_grounded": bool(full_text), "metadata_records": len(metadata),
            "observed_full_text_ids": sorted(observed_reads), "qualitative_findings_checked": False}


async def worker(identity: str) -> None:
    """Capture one predeclared request, retaining errors and partial measurements."""
    verify_seal()
    plan = read_json(OUTPUT / "plan.json")
    task = next(t for t in plan["tasks"] if t["id"] == identity)
    folder = OUTPUT / "capture" / identity
    folder.mkdir(parents=True, exist_ok=True)
    session_root = folder / "session"
    os.environ.update(ATSUITE_RUNTIME="mcp", PROVIDER="", ATSUITE_SESSION_ROOT=str(session_root))
    load_dotenv(ROOT / ".env")
    source_imports(OUTPUT)
    from atsuite_sdk.state import get_state_runtime

    if get_state_runtime().runtime != "mcp":
        raise RuntimeError("Pilot runtime must retain state in a local MCP Session")
    cwd = get_state_runtime().session_dir(identity)
    cwd.mkdir(parents=True, exist_ok=True)
    os.chdir(cwd)
    definitions, access, state = register_tools(OUTPUT, task["workload"])
    recorder = TraceRecorder(folder / "trace", identity, identity)
    collector = TraceCollector(identity, identity, folder / "trace")
    recorder.emit("run_start", task_id=identity, workload=task["workload"])
    model = (RetailModel(recorder, plan["agent"]["model"]) if task["workload"] == "Retail"
             else create_model_client(recorder, plan["agent"]["model"]))
    user_model, user_recorder = None, None
    tools = PilotTools(recorder, collector)
    status, result, validation, failure = "incomplete", {}, None, None
    try:
        if task["workload"] == "Retail":
            user_recorder = TraceRecorder(folder / "user-trace", identity, identity)
            user_model = create_model_client(user_recorder, plan["retail_user_model"])
            tools.user_model = user_model
            tools.user_messages = [{"role": "system", "content": retail_guidelines() +
                '\nReturn only your next customer message as plain text.\n<scenario>\n' +
                json.dumps(task["official_task"]["user_scenario"]) + "\n</scenario>"}]
            prompt = (await tools.speak("Hello! How can I help you today?"))["message"]
            definitions.append({"name": "speak_to_user", "description": "Send a message to the customer and receive their reply. "
                                "Use for authentication, clarification, confirmation, and reporting completed actions.",
                                "parameters": {"type": "object", "properties": {"message": {"type": "string"}},
                                               "required": ["message"]}})
            access["speak_to_user"] = "stateless"
            system = (OUTPUT / "sources/tau2-bench/data/tau2/domains/retail/policy.md").read_text()
            system += "\nUse speak_to_user for dialogue. When the user stops, submit answer with a summary."
        else:
            prompt, system = task["prompt"], "Complete the literature research with real tool evidence."
        model.tool_definitions = definitions

        async def validate(definition, answer, client):
            return {"ok": True, "basis": "validation runs separately after recording"}

        graph_task = {"tool_definitions": definitions, "tool_access": access}
        graph = build_graph(model, tools, graph_task, system, validate, plan["max_iterations"])
        result = await asyncio.wait_for(graph.ainvoke({"user_prompt": prompt, "iteration": 0},
                    {"recursion_limit": 3 * plan["max_iterations"] + 10}), timeout=plan["session_timeout_s"])
        status = result["status"]
        validation = (validate_retail(task, state) if task["workload"] == "Retail"
                      else validate_papers(result.get("answer", {}), tools.calls))
    except Exception as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        (folder / "error.log").write_text(traceback.format_exc())
        recorder.emit("run_error", **failure)
    finally:
        await model.aclose()
        if user_model:
            await user_model.aclose()
        collector.save()
        answer = result.get("answer", {})
        write(folder / "answer.json", answer)
        if state:
            write(folder / "final-db.json", state.db)
        agent_events = [e for e in recorder.events if e["kind"] == "llm"]
        user_events = [e for e in user_recorder.events if e["kind"] == "llm"] if user_recorder else []
        reads, writes = state_totals([a for e in tools.calls for a in e["logical_state"]["accesses"]])
        row = {"task": identity, "workload": task["workload"], "status": status, "error": failure,
               "validation": validation, "business_success": bool(validation and validation["ok"]),
               "D_llm_s": sum(e["duration_s"] for e in agent_events),
               "D_user_s": sum(e["duration_s"] for e in user_events),
               "D_complete": status in {"complete", "failed"} and failure is None,
               "S_read_bytes": reads, "S_write_bytes": writes, "S_total_bytes": reads + writes,
               "S_total_MiB": (reads + writes) / 2**20,
               "tool_calls": len(tools.calls), "tool_errors": sum(bool(e["error"]) for e in tools.calls),
               "llm_calls": len(agent_events), "user_llm_calls": len(user_events),
               "actual_models": sorted({e["actual_model"] for e in agent_events}),
               "usage": {k: sum((e.get("usage") or {}).get(k, 0) or 0 for e in agent_events + user_events)
                         for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
               "plan_sha256": digest(OUTPUT / "plan.json")}
        write(folder / "result.json", row)
        recorder.finish({"status": status, "answer": answer, "validation": validation, "error": failure})
        if user_recorder:
            user_recorder.finish({"status": status})
        print(json.dumps({"finished": identity, **{k: row[k] for k in ("status", "business_success", "D_llm_s", "S_total_MiB")}}), flush=True)


async def run_all() -> None:
    """Run each selected task once in a fresh process; completed receipts are never replaced."""
    verify_seal()
    plan = read_json(OUTPUT / "plan.json")
    gate = asyncio.Semaphore(plan["concurrency"])
    paper_gate = asyncio.Semaphore(plan["paper_concurrency"])

    async def run_task(task):
        async with gate:
            folder = OUTPUT / "capture" / task["id"]
            if (folder / "result.json").exists():
                return
            if (folder / "trace").exists():
                raise RuntimeError("Unfinished attempt exists; preserve it before a separately labelled retry")
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "worker.log").open("w") as log:
                process = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.workload_pilot", "worker", task["id"],
                            cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                            env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "",
                                 "ATSUITE_SESSION_ROOT": str(folder / "session")})
                try:
                    await asyncio.wait_for(process.wait(), plan["session_timeout_s"] + 180)
                except TimeoutError:
                    process.kill()
                    await process.wait()
                print(json.dumps({"worker": task["id"], "exit_code": process.returncode}), flush=True)
    async def scheduled(task):
        if task["workload"] == "PaperSearch":
            async with paper_gate:
                await run_task(task)
        else:
            await run_task(task)

    await asyncio.gather(*(scheduled(t) for t in plan["tasks"]))


def log_summary(rows: list[dict]) -> dict:
    """Describe positive-S measured points, keeping zeros and incomplete runs explicit."""
    complete = [r for r in rows if r.get("D_complete", True)]
    positive = [r for r in complete if float(r["S_total_MiB"]) > 0 and float(r["D_llm_s"]) > 0]
    result = {"n": len(rows), "complete": len(complete), "positive_S": len(positive),
              "zero_S": sum(float(r["S_total_MiB"]) == 0 for r in complete),
              "business_successes": sum(r.get("business_success", False) for r in rows)}
    for key in ("D_llm_s", "S_total_MiB"):
        values = sorted(float(r[key]) for r in positive)
        if values:
            result[key] = {"min": values[0], "median": statistics.median(values), "max": values[-1],
                           "log10_width": math.log10(values[-1]) - math.log10(values[0])}
    return result


def report() -> None:
    """Compare all measured points; never replace absent or zero state with positive constants."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plan = read_json(OUTPUT / "plan.json")
    rows = [read_json(OUTPUT / "capture" / t["id"] / "result.json") for t in plan["tasks"]
            if (OUTPUT / "capture" / t["id"] / "result.json").exists()]
    baseline = [r for r in csv.DictReader((ROOT / "figure/e3/state-vs-llm/requests.csv").open())
                if r["workload"] == "ScientificComputation"]
    groups = {"ScientificComputation": baseline, **{w: [r for r in rows if r["workload"] == w]
                                                for w in ("Retail", "PaperSearch")}}
    summary = {w: log_summary(rs) for w, rs in groups.items()}
    pairs = {}
    for left, right in itertools.combinations(groups, 2):
        ranges = [summary[w] for w in (left, right)]
        pair = {}
        for axis in ("D_llm_s", "S_total_MiB"):
            if all(axis in r for r in ranges):
                a, b = [r[axis] for r in ranges]
                pair[axis + "_log10_overlap"] = max(0, min(math.log10(a["max"]), math.log10(b["max"]))
                                                       - max(math.log10(a["min"]), math.log10(b["min"])))
                pair[axis + "_median_ratio"] = max(a["median"], b["median"]) / min(a["median"], b["median"])
                pair[axis + "_ranges_intersect"] = max(a["min"], b["min"]) <= min(a["max"], b["max"])
        pairs[left + "__" + right] = pair
    write(OUTPUT / "summary.json", {"groups": summary, "pairs": pairs,
          "missing": [t["id"] for t in plan["tasks"] if not (OUTPUT / "capture" / t["id"] / "result.json").exists()],
          "limits": ["Eight tasks per candidate, one attempt each: exploratory, not population separation.",
                     "Historic Scientific timings vs new live candidate timings; same requested model/config, different dates.",
                     "D excludes user simulator; its time is separately reported. S counts actual SDK logical snapshots.",
                     "Raw/failed requests are retained; incomplete requests have partial D and are shown separately.",
                     "Axis-aligned range overlap is descriptive, not a clustering hypothesis test."]})
    with (OUTPUT / "requests.csv").open("w") as stream:
        fields = ["task", "workload", "status", "business_success", "D_complete", "D_llm_s", "D_user_s",
                  "S_total_MiB", "S_read_bytes", "S_write_bytes", "tool_calls", "tool_errors", "llm_calls"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    fig, (ax, zero) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                 gridspec_kw={"height_ratios": [5, 1], "hspace": .08})
    colors = {"ScientificComputation": "#8db8f2", "Retail": "#159b73", "PaperSearch": "#d78920"}
    for workload, values in groups.items():
        positive = [r for r in values if float(r["S_total_MiB"]) > 0 and float(r["D_llm_s"]) > 0]
        for incomplete in (False, True):
            subset = [r for r in positive if (not r.get("D_complete", True)) == incomplete]
            if subset:
                ax.scatter([float(r["D_llm_s"]) for r in subset], [float(r["S_total_MiB"]) for r in subset],
                           c=colors[workload], s=40, marker="x" if incomplete else "o", alpha=.75,
                           label=f"{workload} ({len(subset)})" + (" partial" if incomplete else ""))
        zs = [r for r in values if float(r["S_total_MiB"]) == 0 and float(r["D_llm_s"]) > 0]
        zero.scatter([float(r["D_llm_s"]) for r in zs], [list(groups).index(workload)] * len(zs),
                     c=colors[workload], s=35)
    ax.set(xscale="log", yscale="log", ylabel="S: logical state reads + writes (MiB)")
    zero.set(xscale="log", xlabel="D: total agent LLM time (s)", ylabel="S = 0", ylim=(-.5, 2.5))
    zero.set_yticks([])
    for current in (ax, zero):
        current.grid(which="major", linestyle=":", alpha=.4)
    ax.legend(fontsize=9)
    fig.suptitle("Predeclared workload pilot; all 71 Scientific requests retained")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT / ("state_vs_llm." + suffix), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"groups": summary, "pairs": pairs}, indent=2))


def main() -> None:
    """Prepare, execute or summarize the isolated workload-selection pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "worker", "report"))
    parser.add_argument("identity", nargs="?")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "worker":
        asyncio.run(worker(args.identity))
    elif args.command == "run":
        asyncio.run(run_all())
    else:
        report()


if __name__ == "__main__":
    main()
