"""Capture the retained Scientific71 cases with native Codex and Bailian Qwen27B."""

import argparse
import asyncio
import copy
import csv
import importlib.metadata
import json
import math
import os
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from experiments.e3 import bailian_probe
from experiments.e3.capture_model import write
from experiments.e3.codex_bailian_capture import TimedTools
from experiments.e3.codex_gpt_oss import dimension, stage_input
from experiments.e3.convert_codex_traces import build_atg, native_decisions
from experiments.e3.manifest import digest
from experiments.e3.plot_codex_bailian import events, rpc_measurements, tool_measurements, write_csv

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "traces/datasets/scientific-71"
OUTPUT = ROOT / "traces/codex/qwen3.5-27b/scientific-71/2026-11-08"
SOURCE = ROOT / "results/e3-codex-gpt-oss"


def selected_science(plan: dict) -> list[dict]:
    """Keep the original 71 definitions; only order representative cases first."""
    tasks = copy.deepcopy([t for t in plan["tasks"] if t["workload"] == "ScientificComputation"])
    assert len(tasks) == len({t["id"] for t in tasks}) == 71
    first = [min(tasks, key=lambda t: dimension(t["definition"])), max(tasks, key=lambda t: dimension(t["definition"]))]
    return first + [t for t in tasks if t not in first]


def prepare() -> None:
    """Recover checksum-identical retained uploads and freeze the new experiment."""
    assert not OUTPUT.exists() and not DATASET.exists(), "Preserve existing captures and dataset"
    assert digest(SOURCE / "plan.json") == json.loads((SOURCE / "seal.json").read_text())["plan_sha256"]
    parent = json.loads((SOURCE / "plan.json").read_text())
    tasks = selected_science(parent)
    inputs = DATASET / "inputs"
    inputs.mkdir(parents=True)
    for task in tasks:
        definition = task["definition"]
        declared = definition["readiness"]["inputs"]["files"][0]
        original = SOURCE / "scientific/inputs" / declared["name"]
        assert original.is_file() and digest(original) == declared["sha256"]
        path = stage_input(original, inputs)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                matrix, rhs = data["A"], data["B"]
        else:
            data = json.loads(path.read_text())
            matrix, rhs = np.asarray(data["A"]), np.asarray(data["B"])
        size = dimension(definition)
        assert matrix.shape == (size, size) and rhs.ndim == 2 and rhs.shape[0] == size
        assert np.isfinite(matrix).all() and np.isfinite(rhs).all()
        if "input_npz" in definition["verification"]:
            definition["verification"]["input_npz"] = str(path)
        if "path" in declared:
            declared["path"] = str(path)
    files = {str(p): digest(p) for p in inputs.iterdir()}
    write(DATASET / "plan.json", {"dataset_revision": "scientific-71-v1", "tasks": tasks,
        "counts": {"ScientificComputation": 71}, "source_plan_sha256": digest(SOURCE / "plan.json"),
        "changes": "Original task IDs, prompts, arrays, schemas and tolerances retained. Verification upload paths rebound to checksum-identical retained files.",
        "files": files})
    write(DATASET / "seal.json", {"plan_sha256": digest(DATASET / "plan.json")})
    OUTPUT.mkdir(parents=True)
    raw = OUTPUT / "raw"
    staged = raw / "scientific/inputs"
    staged.mkdir(parents=True)
    for path in inputs.iterdir():
        stage_input(path, staged)
    reference = ROOT / "results/e3-codex-qwen35-27b-easy-142/plan.json"
    base = json.loads(reference.read_text())
    sources = [Path(__file__).resolve(), SOURCE / "plan.json", SOURCE / "seal.json", reference,
        DATASET / "plan.json", DATASET / "seal.json",
        *[ROOT / "experiments/e3" / (name + ".py") for name in ["bailian_probe", "codex_gpt_oss", "codex_capture",
          "codex_bailian_capture", "codex_api_timing", "omp_api_timing", "responses_tools", "workload_pilot",
          "factorial_selection", "pilot_tools", "filesystem_validation", "plot_state_vs_llm"]],
        *[ROOT / "atsuite_sdk" / name for name in ["state.py", "abstract.py"]],
        *list((ROOT / "benchmarks/ScientificComputation/nodes/tensor_workspace").glob("*.py"))]
    files.update({str(p): digest(p) for p in sources})
    plan = {key: base[key] for key in ["model", "api_base_url", "api_key_env", "model_settings", "retail_user_model", "codex_version", "measurement"]}
    plan.update(tasks=tasks, preflight=[], files=files, dataset_revision="scientific-71-v1", concurrency=2,
        attempts_per_task=1, numerical_threads=2, native_turn_timeout_s=600,
        runtime="Host independent processes; one resident MCP session per case; no Docker or cloud tool execution.",
        attempt_policy="One initial attempt per task; no score retries or verifier feedback. Keep failures. Stop dispatch on authentication/configuration errors, missing receipts or incomplete SDK observations.",
        versions={name: importlib.metadata.version(name) for name in ["numpy", "openai", "fastmcp"]})
    write(raw / "plan.json", plan)
    write(raw / "seal.json", {"plan_sha256": digest(raw / "plan.json")})
    write(OUTPUT / "manifest.json", {"schema_version": 1, "harness": "codex", "model": plan["model"],
        "dataset": "scientific-71-v1", "workloads": {"ScientificComputation": 71}, "capture_status": "prepared",
        "raw_directory": "raw", "contains_retries": False, "concurrency": 2,
        "tool_environment": plan["runtime"], "format": "native-codex-with-api-timing"})
    catalog_path = ROOT / "traces/catalog.json"
    catalog = json.loads(catalog_path.read_text())
    assert not any(r["dataset"] == "scientific-71-v1" for r in catalog["runs"])
    catalog["datasets"].append({"id": "scientific-71-v1", "directory": "datasets/scientific-71", "counts": {"ScientificComputation": 71}})
    catalog["runs"].append({"harness": "codex", "model": plan["model"], "dataset": "scientific-71-v1",
        "manifest": str((OUTPUT / "manifest.json").relative_to(ROOT / "traces"))})
    write(catalog_path, catalog)
    print(json.dumps({"tasks": 71, "input_bytes": sum(p.stat().st_size for p in inputs.iterdir()),
                      "output": str(OUTPUT), "concurrency": 2}), flush=True)


def verify_plan(identity: str | None = None) -> dict:
    """Validate the specific task and every non-input producer asset before inference."""
    raw = OUTPUT / "raw"
    assert digest(raw / "plan.json") == json.loads((raw / "seal.json").read_text())["plan_sha256"]
    plan = json.loads((raw / "plan.json").read_text())
    assert len(plan["tasks"]) == 71 and plan["model"] == "qwen3.5-27b"
    input_paths = {str(p): p for p in (DATASET / "inputs").iterdir()}
    relevant = next((t for t in plan["tasks"] if t["id"] == identity), None)
    filename = relevant["definition"]["readiness"]["inputs"]["files"][0]["name"] if relevant else None
    for name, checksum in plan["files"].items():
        if identity is not None and name in input_paths and Path(name).name != filename:
            continue
        assert digest(Path(name)) == checksum, name
    return plan


async def worker(identity: str) -> None:
    """Reuse the timed native capture and retain the actual candidate solution."""
    from experiments.e3 import codex_gpt_oss as capture

    plan = verify_plan(identity)
    assert identity in {t["id"] for t in plan["tasks"]}
    capture.PilotTools = TimedTools
    await bailian_probe.worker(OUTPUT / "raw", identity)
    folder = OUTPUT / "raw/formal" / identity
    row = json.loads((folder / "probe-result.json").read_text())
    from benchmarks.ScientificComputation.nodes.tensor_workspace.implementation import tensor_workspace

    names = tensor_workspace.names()
    tensor_shapes = {name: list(tensor_workspace.load(name).shape) for name in names}
    write(folder / "final-tensors.json", {"names": names, "shapes": tensor_shapes,
        "scope": "Post-capture artifact export; not charged to candidate LLM or tool measurements."})
    solution = row["validation"].get("solution_tensor")
    if solution in names:
        np.savez_compressed(folder / "solution.npz", solution=tensor_workspace.load(solution))


async def run(limit: int | None) -> None:
    """Use two bounded independent processes and preserve every terminal result."""
    plan = verify_plan()
    pending = [t for t in plan["tasks"] if not (OUTPUT / "raw/formal" / t["id"] / "probe-result.json").exists()]
    if limit is not None:
        pending = pending[:limit]
    semaphore, stop = asyncio.Semaphore(2), asyncio.Event()

    async def launch(task):
        async with semaphore:
            if stop.is_set():
                return
            folder = OUTPUT / "raw/formal" / task["id"]
            try:
                assert not (folder / "started.json").exists(), "Preserve interrupted attempt: " + str(folder)
                folder.mkdir(parents=True)
                with (folder / "worker.log").open("w") as log:
                    child = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.capture_scientific_qwen",
                        "worker", "--identity", task["id"], cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "ATSUITE_SESSION_ROOT": str(folder / "session"),
                             "CODEX_HOME": str(folder / "codex-home"), "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
                    await child.wait()
                assert child.returncode == 0 and (folder / "probe-result.json").exists(), str(folder)
                row = json.loads((folder / "probe-result.json").read_text())
                calls = events(folder / "api/llm-api-calls.jsonl")
                assert not any(c.get("http_status") in (401, 403, 404) for c in calls), str(folder)
                assert "Incomplete logical state observation" not in str(row["error"]), str(folder)
                print(json.dumps({"task": row["id"], "passed": row["success"], "error": row["error"],
                    "api_calls": row["api_calls"], "D_s": row["D_api_s"], "S_MiB": row["S_total_MiB"]}), flush=True)
            except Exception:
                stop.set()
                raise

    results = await asyncio.gather(*(launch(t) for t in pending), return_exceptions=True)
    errors = [str(r) for r in results if isinstance(r, BaseException)]
    receipts = [json.loads(p.read_text()) for p in (OUTPUT / "raw/formal").glob('*/probe-result.json')]
    write(OUTPUT / "status.json", {"completed": len(receipts), "planned": 71, "passed": sum(r['success'] for r in receipts), "gate_errors": errors})
    assert not errors, errors


def collect() -> dict:
    """Audit all raw timings/state and export complete cases as the same ATG format."""
    plan = verify_plan()
    rows, calls, tool_rows, rpc_rows, state_rows = [], [], [], [], []
    converted = OUTPUT / "captures"
    converted.mkdir(exist_ok=True)
    for task in plan["tasks"]:
        folder = OUTPUT / "raw/formal" / task["id"]
        if not (folder / "probe-result.json").exists():
            continue
        row = json.loads((folder / "probe-result.json").read_text())
        api = events(folder / "api/llm-api-calls.jsonl")
        assert len(api) == row["api_calls"]
        assert not api or math.isclose(sum(c["duration_s"] for c in api), row["D_api_s"], abs_tol=1e-8)
        recorded = events(folder / "trace/events.jsonl")
        tools, accesses, coverage = tool_measurements(recorded, task)
        rpcs = rpc_measurements(folder, task)
        coverage = coverage and Counter(t['tool'] for t in tools) == Counter(r['tool'] for r in rpcs) and all(r['complete'] for r in rpcs)
        assert sum(a['bytes'] for a in accesses if a['operation']=='read') == row['S_read_bytes']
        assert sum(a['bytes'] for a in accesses if a['operation']=='write') == row['S_write_bytes']
        complete = bool(row['D_complete'] and coverage and api)
        format_error, exported = None, False
        if complete:
            try:
                paths = sorted(folder.glob('codex/rounds/*/rollout.jsonl'))
                requests = native_decisions(events(paths[-1]), api)
                backend = [r for r in recorded if r['kind']=='tool']
                clocks = [r for r in recorded if r['kind']=='tool_timing']
                payload = build_atg(requests, backend, clocks, [], '__no_filesystem_paths__', task['id'])
                target = converted / task['id']
                target.mkdir(exist_ok=True)
                write(target / 'trace.atg.json', payload)
                input_file = DATASET / 'inputs' / task['definition']['readiness']['inputs']['files'][0]['name']
                write(target / 'replay.json', {'schema_version':1, 'format':'atsuite-atg-v1', 'task':task['id'],
                    'workload':'ScientificComputation','harness':'codex','model':plan['model'],'trace':'trace.atg.json',
                    'initial_state':{'kind':'immutable_scientific_problem','file':str(input_file.relative_to(ROOT/'traces')),
                                     'sha256':digest(input_file),'tool_environment_variable':'ATSUITE_SCIENTIFIC_PROBLEMS'},
                    'original_business_passed':row['success'],'validation':row['validation'],
                    'measurement':payload['measurement'],'cloud_execution_verified':False,
                    'state_policy':{'mcp':'Initialize once; keep resident tensors.','faas':'Restore from object storage per call; save after writes.'}})
                write(target/'source-result.json',row)
                (target/'llm-requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in requests))
                if (folder/'solution.npz').exists():shutil.copyfile(folder/'solution.npz',target/'solution.npz')
                shutil.copyfile(folder/'final-tensors.json',target/'final-tensors.json')
                exported=True
            except (AssertionError, KeyError, ValueError, IndexError) as exc:
                format_error=type(exc).__name__+': '+str(exc)
        rows.append({'task':task['id'],'workload':'ScientificComputation','business_passed':row['success'],
            'capture_complete':complete,'atg_exported':exported,'directory':'captures/'+task['id'] if exported else 'raw/formal/'+task['id'],
            'retry_round':0,'llm_calls':len(api),'D_llm_s':row['D_api_s'],'S_read_bytes':row['S_read_bytes'],
            'S_write_bytes':row['S_write_bytes'],'backend_tool_calls':row['tool_calls'],
            'backend_tool_total_s':sum(t['duration_s'] for t in tools),'error':json.dumps(row['error']),
            'format_error':format_error,'relative_residual':row['validation'].get('relative_residual')})
        calls.extend({'task':task['id'],**c} for c in api)
        tool_rows.extend(tools);rpc_rows.extend(rpcs);state_rows.extend(accesses)
    measurements=OUTPUT/'measurements';measurements.mkdir(exist_ok=True)
    for name, values in [('requests',rows),('tool-execution-times',tool_rows),('tool-rpc-times',rpc_rows)]:
        write_csv(measurements/(name+'.csv'),values)
    for name, values in [('llm-api-calls',calls),('state-accesses',state_rows)]:
        (measurements/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in values))
    (OUTPUT/'attempts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    summary={'planned':71,'completed':len(rows),'passed':sum(r['business_passed'] for r in rows),
        'capture_complete':sum(r['capture_complete'] for r in rows),'atg_exported':sum(r['atg_exported'] for r in rows),
        'llm_calls':len(calls),'D_llm_s':sum(c['duration_s'] for c in calls),
        'backend_tool_calls':len(tool_rows),'concurrency':2,'model':'qwen3.5-27b',
        'workload':'ScientificComputation','contains_retries':False,'cloud_execution_verified':False,
        'raw_plan_sha256':digest(OUTPUT/'raw/plan.json')}
    write(OUTPUT/'summary.json',summary)
    manifest=json.loads((OUTPUT/'manifest.json').read_text());manifest.update(capture_status='complete' if len(rows)==71 else 'in_progress',
        format='atsuite-atg-v1-with-native-evidence',attempt_index='attempts.jsonl',measurements='measurements',summary='summary.json')
    write(OUTPUT/'manifest.json',manifest)
    print(json.dumps(summary),flush=True)
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','worker','collect'])
    parser.add_argument('--identity');parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='worker':asyncio.run(worker(args.identity))
    elif args.action=='run':asyncio.run(run(args.limit))
    else:collect()
