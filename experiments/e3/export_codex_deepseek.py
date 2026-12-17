"""Export original DeepSeek captures, retaining intermediate tool-error evidence."""

import json
import shutil
from pathlib import Path

from experiments.e3 import capture_codex_deepseek as capture
from experiments.e3.capture_model import write
from experiments.e3.convert_codex_traces import build_atg, validate_atg
from experiments.e3.manifest import digest


def error_aware_atg(requests, tools, clocks, customers, workspace, identity) -> dict:
    """Retain backend errors and native customer waits with original streaming releases."""
    errors = {tool["key"]: tool["error"] for tool in tools if tool["error"] is not None}
    customer_calls = [call for request in requests for call in request["frozen_output"]["calls"]
                      if call["name"] == "speak_to_user"]
    customer_clocks = [clock for clock in clocks if clock["category"] == "customer_simulation"]
    assert len(customer_calls) == len(customer_clocks), "Missing native customer call timing"
    waits, consumed = {}, set()
    observed = [{**tool, "error": None} for tool in tools]
    for call, clock in zip(customer_calls, customer_clocks):
        nested = [i for i, customer in enumerate(customers)
                  if clock["started_ns"] <= customer["started_ns"] <= customer["ended_ns"] <= clock["ended_ns"]]
        assert len(nested) == 1 and nested[0] not in consumed, "Ambiguous customer timing"
        customer = customers[nested[0]]
        assert customer["dialogue"]["agent_message"] == call["args"]["message"], "Customer dialogue mismatch"
        assert call["released_ns"] <= clock["started_ns"] + 1_000_000
        assert clock["tool_name"] == "speak_to_user" and clock["error_type"] is None
        consumed.add(nested[0])
        waits[clock["key"]] = customer
        observed.append({"key": clock["key"], "tool_name": call["name"], "args": call["args"],
            "result": call["native_output"], "duration_s": clock["duration_s"], "error": None,
            "logical_state": {"complete": True, "accesses": []}})
    timings = {clock["key"]: clock for clock in clocks}
    observed.sort(key=lambda tool: timings[tool["key"]]["started_ns"])
    # Adapt the frozen builder's backend-only contract, then restore customer roles/errors.
    adapted_clocks = [{**clock, "category": "backend_tool"} if clock["key"] in waits else clock for clock in clocks]
    graph = build_atg(requests, observed, adapted_clocks,
                      [customer for i, customer in enumerate(customers) if i not in consumed], workspace, identity)
    restored = set()
    for node in list(graph["nodes"]):
        metadata = node.get("metadata", {})
        key = metadata.get("source_key")
        if node["type"] == "tool_use" and key in errors:
            metadata["captured_error"] = errors[key]
            restored.add(key)
        if node["type"] == "tool_use" and key in waits:
            customer = waits[key]
            finish = {"id": len(graph["nodes"]), "name": "customer_wait_complete", "type": "start",
                      "time": 0, "output": None, "edge_to": node["edge_to"],
                      "metadata": {"role": "customer_simulation", "source_key": key}}
            graph["nodes"].append(finish)
            node.update(type="start", name="customer_wait", time=0,
                        edge_to=[{"id": finish["id"], "interval": customer["duration_s"] * 1000, "params": {}}])
            metadata.pop("logical_state")
            metadata.pop("sdk_observed_duration_s")
            metadata.update(role="customer_simulation", native_tool="speak_to_user", dialogue=customer["dialogue"],
                customer_started_ns=customer["started_ns"], customer_ended_ns=customer["ended_ns"])
    assert restored == errors.keys()
    graph["measurement"].update(tool_calls=len(tools), customer_tool_calls=len(waits),
                               customer_wait_s=sum(customer["duration_s"] for customer in customers))
    graph["tool_error_policy"] = "Original error outputs and explicit captured_error metadata retained; no calls dropped or retried. Cloud tool-error handling has not been verified."
    validate_atg(graph)
    return graph


def collect() -> dict:
    """Audit the original batch and seal the derived artifacts; never call a model."""
    capture.build_atg = error_aware_atg
    summary = capture.collect()
    output = capture.OUTPUT
    manifest = json.loads((output / "manifest.json").read_text())
    for key in ("concurrency", "scientific_concurrency", "effective_dispatch"):
        if key in manifest:
            summary[key] = manifest[key]
    errors = []
    for path in (output / "captures").glob("*/trace.atg.json"):
        graph = json.loads(path.read_text())
        errors.extend({"task": path.parent.name, "source_key": n["metadata"]["source_key"],
                       "tool": n["name"], "error": n["metadata"]["captured_error"]}
                      for n in graph["nodes"] if n.get("metadata", {}).get("captured_error") is not None)
    summary.update(intermediate_tool_errors=len(errors), export_source_sha256=digest(Path(__file__)))
    write(output / "summary.json", summary)
    write(output / "raw/summary.json", summary)
    write(output / "intermediate-tool-errors.json", {"errors": errors})
    snapshot = output / "producer-source/experiments/e3/export_codex_deepseek.py"
    shutil.copyfile(__file__, snapshot)
    artifacts = [p for p in (output / "captures").rglob("*") if p.is_file()]
    artifacts += [p for p in (output / "producer-source").rglob("*") if p.is_file()]
    artifacts += [output / name for name in ("attempts.jsonl", "summary.json", "manifest.json", "intermediate-tool-errors.json")]
    artifacts += list((output / "dispatches").rglob("*json"))
    write(output / "conversion-seal.json", {"model_calls_during_export": 0,
        "exporter_sha256": digest(Path(__file__)),
        "files": {str(p.relative_to(output)): digest(p) for p in artifacts}})
    return summary


if __name__ == "__main__":
    collect()
