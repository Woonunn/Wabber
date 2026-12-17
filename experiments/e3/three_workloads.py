"""Replace DataSci arrivals with 54 new live requests across the other workloads."""

import argparse
import asyncio
import copy
import csv
import fcntl
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from atsuite.tracing.storage import read_text, trace_path
from atsuite.workload import extract_profile
from experiments.e3.capture_model import ROOT, _capture, write
from experiments.e3.independent import prepared, stage_scientific
from experiments.e3.independent_inputs import derive
from experiments.e3.manifest import digest

SOURCE = ROOT / "results/e3-independent"
WORKLOADS = ("TravelPlanner", "ClaudeCodeReview", "ScientificComputation")


def ordinal(task: dict) -> int:
    """Recover a request's predeclared derivation number within its family."""
    prefix = task["family_id"] + "-request-"
    return int(task["id"][len(prefix):]) if task["id"].startswith(prefix) else 0


def assign_arrivals(requests: list[dict], additions: list[dict], seed: int) -> list[dict]:
    """Preserve all arrival metadata and replace only the 54 DataSci assignments."""
    if Counter(r["workload"] for r in requests) != {
        "DataSciBench": 54, **dict.fromkeys(WORKLOADS, 53),
    } or Counter(t["workload"] for t in additions) != dict.fromkeys(WORKLOADS, 18):
        raise ValueError("Expected 54 DataSci slots and 18 new requests per remaining workload")
    additions = copy.deepcopy(additions)
    random.Random(seed).shuffle(additions)
    replacements = iter(additions)
    result = []
    for request in requests:
        row = copy.deepcopy(request)
        if row["workload"] == "DataSciBench":
            replacement = next(replacements)
            row.update(task=replacement["id"], workload=replacement["workload"])
        result.append(row)
    assert Counter(r["workload"] for r in result) == dict.fromkeys(WORKLOADS, 71)
    assert len({r["task"] for r in result}) == len({r["arrival_id"] for r in result}) == 213
    return result


def prepare(source: Path, output: Path) -> dict:
    """Retain 159 existing records and predeclare 18 independently captured additions per workload."""
    original = json.loads((source / "plan.json").read_text())
    index = json.loads((source / "capture-index.json").read_text())
    lock = json.loads((source / "preparation-seal.json").read_text())
    evidence = json.loads((source / "capture-evidence-seal.json").read_text())
    if digest(source / "plan.json") != lock["plan_sha256"] or index["plan_sha256"] != lock["plan_sha256"]:
        raise ValueError("Original plan/index identity changed")
    if digest(source / "capture-index.json") != (source / "capture-index.sha256").read_text().split()[0]:
        raise ValueError("Original capture index changed")
    if evidence["capture_index_sha256"] != digest(source / "capture-index.json"):
        raise ValueError("Original capture evidence changed")
    captures = {c["id"]: c for c in index["captures"]}
    retained = [copy.deepcopy(t) for t in original["tasks"] if t["workload"] in WORKLOADS]
    if Counter(t["workload"] for t in retained) != dict.fromkeys(WORKLOADS, 53):
        raise ValueError("Original dataset must contain 53 requests per retained workload")
    metadata = {source / name for name in ("plan.json", "capture-index.json", "preparation-seal.json", "capture-evidence-seal.json")}
    paths = set(metadata)
    documents = {}
    for entry in retained:
        path = Path(entry["manifest"])
        documents[entry["id"]] = json.loads(path.read_text())
        paths.update([path, *map(Path, entry["inputs"]), *map(Path, documents[entry["id"]].get("assets", []))])
        paths.update(p for p in Path(captures[entry["id"]]["trace"]).rglob("*") if p.is_file())
    expected = {**lock["files"], **evidence["files"]}
    for path in paths - metadata:
        if expected.get(str(path.resolve())) != digest(path):
            raise ValueError("Retained input changed: " + str(path))
    output.mkdir(parents=True, exist_ok=False)
    for entry in retained:
        capture = captures[entry["id"]]
        folder = output / "requests" / entry["id"]
        folder.mkdir(parents=True)
        write(folder / "agent.json", capture["actual_agent_config"])
        entry.update(capture=capture["trace"], retained=True,
                     agent_config=str(folder / "agent.json"), source_dataset=str(source))
        paths.add(folder / "agent.json")
    additions = []
    families = sorted({t["family_id"] for t in retained})
    for family in families:
        variants = [t for t in retained if t["family_id"] == family]
        parent = next(t for t in variants if t["id"] == family)
        reference = max(variants, key=ordinal)
        document = documents[parent["id"]]
        original_task = document["tasks"][0]
        for number in range(ordinal(reference) + 1, ordinal(reference) + 4):
            identity = family + f"-request-{number:02d}"
            folder = output / "requests" / identity
            folder.mkdir(parents=True)
            definition, assets = derive(parent, document, original_task, number, folder)
            write(folder / "task.json", {"tasks": [definition], "assets": assets})
            write(folder / "agent.json", captures[reference["id"]]["actual_agent_config"])
            additions.append({"id": identity, "family_id": family, "workload": parent["workload"],
                              "task_id": definition["task_id"], "manifest": str(folder / "task.json"),
                              "inputs": parent["inputs"], "agent_config": str(folder / "agent.json"),
                              "capture": None, "retained": False, "reference_request": reference["id"],
                              "input_origin": "derived request; not an observed user submission"})
            paths.update([folder / "task.json", folder / "agent.json", *map(Path, assets)])
    assert len(families) == 18 and len(additions) == 54
    plan = {"schema": 1, "kind": "three-workload independent dataset", "seed": original["seed"],
            "duration_ms": original["duration_ms"], "source_plan": str(source / "plan.json"),
            "source_index": str(source / "capture-index.json"),
            "source_index_sha256": digest(source / "capture-index.json"),
            "removed_workload": "DataSciBench", "reused_requests": 159, "new_requests": 54,
            "capture_policy": "One execution per new request; original model-client transport retries unchanged.",
            "composition": dict.fromkeys(WORKLOADS, 71),
            "requests": assign_arrivals(original["requests"], additions, original["seed"]),
            "tasks": retained + additions}
    prompts = [json.loads(Path(t["manifest"]).read_text())["tasks"][0]["prompt_sha256"] for t in plan["tasks"]]
    if len(set(prompts)) != 213:
        raise ValueError("New requests duplicate an existing prompt")
    write(output / "plan.json", plan)
    stage_scientific(output, plan)
    support = output / "local-capture"
    (support / "tool-manifests").mkdir(parents=True)
    service = (source / "local-capture/tool_service.py").read_text()
    marker = "str(root / 'results/e3-independent/runtime-inputs/scientific')"
    if service.count(marker) != 1:
        raise ValueError("Scientific input binding in the existing Tool service changed")
    (support / "tool_service.py").write_text(service.replace(marker, repr(str(output / "runtime-inputs/scientific"))))
    paths.add(support / "tool_service.py")
    for workload in WORKLOADS:
        manifest = support / "tool-manifests" / (workload + ".json")
        shutil.copyfile(source / "local-capture/tool-manifests" / manifest.name, manifest)
        paths.add(manifest)
    exports = output / "runtime-manifests"
    exports.mkdir()
    for workload in ("TravelPlanner", "ScientificComputation"):
        group = [json.loads(Path(t["manifest"]).read_text()) for t in plan["tasks"] if t["workload"] == workload]
        path = exports / (workload + ".json")
        write(path, {"tasks": [t for doc in group for t in doc["tasks"]],
                     "assets": sorted({p for doc in group for p in doc.get("assets", [])})})
        paths.add(path)
    write(output / "preparation-seal.json", {"plan_sha256": digest(output / "plan.json"),
                                            "files": {str(p.resolve()): digest(p) for p in sorted(paths)}})
    return plan


async def capture_additions(directory: Path) -> dict:
    """Reuse the Docker capture harness, preserving each family's actual DeepSeek settings."""
    plan = prepared(directory)
    original = json.loads(Path(plan["source_index"]).read_text())
    old = {c["id"]: c for c in original["captures"]}
    additions = [t for t in plan["tasks"] if not t["retained"]]
    arrival_order = {r["task"]: i for i, r in enumerate(plan["requests"])}
    additions.sort(key=lambda t: arrival_order[t["id"]])
    references = {t["id"]: old[t["reference_request"]] for t in additions}
    if any(c["actual_agent_config"]["model"].get("name") != "deepseek-flash"
           or c["actual_agent_config"]["model"].get("provider", "deepseek") != "deepseek"
           for c in references.values()):
        raise ValueError("New requests must preserve the original DeepSeek model")
    selection = {**plan, "tasks": additions,
                 "requests": [r for r in plan["requests"] if r["task"] in references]}
    output = directory / "live-capture"
    output.mkdir(exist_ok=True)
    with (output / "active.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Four measured tensor-session peaks plus two light requests fit the upgraded 16 GiB host.
        return await _capture(selection, references, directory, output, None, 6, heavy_concurrency=4)


def state_observation(directory: Path, capture: dict) -> dict:
    """Audit actual read/write bytes, using a separately certified correction if present."""
    raw_path = trace_path(Path(capture["trace"]) / "trace.json")
    selected = raw_path
    certificate = directory / "state-observations" / capture["id"] / "certificate.json"
    source = "native_capture"
    if certificate.exists():
        proof = json.loads(certificate.read_text())
        if (proof["raw_trace_sha256"] != digest(raw_path) or proof["tool_body_calls"] != 0
                or proof["exact_error_match"] is not True):
            raise ValueError("Invalid state recovery evidence: " + capture["id"])
        selected = trace_path(certificate.parent / "trace.json")
        source = "verified_preexecution_rejection"
    trace = json.loads(read_text(selected))
    tools = [s for s in trace["spans"] if s["kind"] == "tool"]
    profile = extract_profile(trace)
    if (profile["metrics"]["state_bytes"] is None
            or any(s.get("metadata", {}).get("logical_state", {}).get("complete") is not True for s in tools)):
        raise ValueError("Missing complete state observations: " + capture["id"])
    accesses = [a for s in tools for a in s["metadata"]["state_accesses"]]
    reads = sum(a["bytes"] for a in accesses if a["operation"] == "read")
    writes = sum(a["bytes"] for a in accesses if a["operation"] == "write")
    assert reads + writes == profile["metrics"]["state_bytes"]
    return {"task": capture["id"], "workload": capture["workload"], "request_id": trace["request_id"],
            "tool_calls": len(tools), "read_bytes": reads, "write_bytes": writes,
            "state_bytes": reads + writes, "state_reads": profile["metrics"]["state_reads"],
            "state_writes": profile["metrics"]["state_writes"], "source": source,
            "raw_trace": str(raw_path), "state_trace": str(selected)}


def assemble(directory: Path) -> dict:
    """Publish only 213 distinct real Capture identities, preserving unsuccessful business outcomes."""
    plan = prepared(directory)
    original = json.loads(Path(plan["source_index"]).read_text())
    old = {c["id"]: c for c in original["captures"]}
    live = json.loads((directory / "live-capture/capture-index.json").read_text())
    new = {c["id"]: c for c in live["captures"]}
    if len(new) != 54 or any(c["capture_status"] != "complete" for c in new.values()):
        raise ValueError("54 complete new Captures are required before publishing the dataset")
    revision_path = directory / "capture-revisions.json"
    revisions = json.loads(revision_path.read_text()) if revision_path.exists() else {"attempts": []}
    records, identities, responses, evidence, state_rows = [], set(), set(), {}, []
    for entry in plan["tasks"]:
        if entry["retained"]:
            record = {**copy.deepcopy(old[entry["id"]]), "original_retained": old[entry["id"]]["retained"],
                      "retained": True, "source_dataset": str(Path(plan["source_index"]).parent)}
        else:
            row = new[entry["id"]]
            if row["capture_status"] != "complete":
                raise ValueError("Incomplete live Capture: " + entry["id"])
            config = json.loads((Path(row["trace"]).parent / "config.json").read_text())
            expected = json.loads(Path(entry["agent_config"]).read_text())
            if {k: v for k, v in config.items() if k != "tool"} != expected:
                raise ValueError("Original DeepSeek agent settings were changed")
            record = {**row, "retained": False, "task_manifest": entry["manifest"],
                      "original_live_trace": row["trace"], "live_request_id": row["request_id"],
                      "business_success": row["task_status"] == "complete", "actual_agent_config": expected,
                      "infrastructure_retries": [a for a in revisions["attempts"] if a["task"] == entry["id"]]}
            state = state_observation(directory, record)
            record["state_observation"] = state
            state_rows.append(state)
        events = [json.loads(line) for line in read_text(Path(record["original_live_trace"]) / "events.jsonl").splitlines()]
        start = next(e for e in events if e["kind"] == "run_start")
        definition = json.loads(Path(entry["manifest"]).read_text())["tasks"][0]
        llms = [e for e in events if e["kind"] == "llm" and e.get("source") == "live_official_api"]
        identity = start["request_id"]
        if (not llms or identity in identities or identity != record["live_request_id"]
                or start["prompt_sha256"] != definition["prompt_sha256"]):
            raise ValueError("Missing, reused, or mismatched original live Capture: " + entry["id"])
        identities.add(identity)
        for event in llms:
            if event["response_id"] in responses:
                raise ValueError("Model response reused between requests")
            responses.add(event["response_id"])
        for path in Path(record["trace"]).rglob("*"):
            if path.is_file():
                evidence[str(path.resolve())] = digest(path)
        records.append(record)
    assert len(records) == len(identities) == 213
    assert Counter(r["workload"] for r in records) == dict.fromkeys(WORKLOADS, 71)
    summary = {"requests": 213, "reused": 159, "new_independent_captures": 54,
               "new_executions_including_infrastructure_retries": 54 + len(revisions["attempts"]),
               "archived_infrastructure_failures": len(revisions["attempts"]),
               "new_captures_with_complete_state_observation": len(state_rows),
               "distinct_live_request_ids": len(identities),
               "business_valid": sum(r["business_success"] for r in records),
               "business_failed": sum(not r["business_success"] for r in records),
               "by_workload": {w: {"requests": 71, "reused": 53, "new": 18,
                                    "valid": sum(r["workload"] == w and r["business_success"] for r in records)}
                               for w in WORKLOADS}}
    for path in (directory / "live-capture/attempt-history").rglob("*"):
        if path.is_file():
            evidence[str(path.resolve())] = digest(path)
    if revision_path.exists():
        evidence[str(revision_path.resolve())] = digest(revision_path)
    for path in (directory / "state-observations").rglob("*"):
        if path.is_file():
            evidence[str(path.resolve())] = digest(path)
    write(directory / "capture-index.json", {"schema": 1, "kind": plan["kind"],
          "plan_sha256": digest(directory / "plan.json"), "duration_ms": plan["duration_ms"],
          "summary": summary, "requests": plan["requests"], "captures": records,
          "limits": ["Review requests reuse existing PR fixtures; distinct model executions do not imply unrelated projects.",
                     "Original and new business failures remain explicit; no successful-Replay or cloud-cost seal is claimed."]})
    checksum = digest(directory / "capture-index.json")
    (directory / "capture-index.sha256").write_text(checksum + "  capture-index.json\n")
    write(directory / "capture-evidence-seal.json", {"capture_index_sha256": checksum, "files": evidence})
    with (directory / "new-state.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(state_rows[0]))
        writer.writeheader()
        writer.writerows(state_rows)
    by_id = {r["id"]: r for r in records}
    with (directory / "requests.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["arrival_id", "relative_arrival_ms", "task", "workload",
                                                   "retained", "live_request_id", "business_success", "trace"])
        writer.writeheader()
        for request in plan["requests"]:
            capture = by_id[request["task"]]
            writer.writerow({**{k: request[k] for k in ("arrival_id", "relative_arrival_ms", "task", "workload")},
                             **{k: capture[k] for k in ("retained", "live_request_id", "business_success", "trace")}})
    return summary


def main() -> None:
    """Prepare, independently capture, and assemble the requested three-workload dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/e3-three-workloads")
    args = parser.parse_args()
    directory = args.directory.resolve()
    load_dotenv(ROOT / ".env")
    if not directory.exists():
        prepare(SOURCE, directory)
    asyncio.run(capture_additions(directory))
    print(json.dumps(assemble(directory), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
