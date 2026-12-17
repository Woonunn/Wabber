"""Review explicit JSON embedded in native prose without changing model traces."""

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from experiments.e3.capture_scientific_qwen import OUTPUT, ROOT, collect, verify_plan
from experiments.e3.capture_model import write
from experiments.e3.manifest import digest
from experiments.e3.plot_codex_bailian import events, write_csv


def reported_tensor(text: str) -> str:
    """Require one unambiguous explicit solution_tensor value; never invent a name."""
    names = set()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = json.JSONDecoder().raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("solution_tensor"), str):
            names.add(value["solution_tensor"])
    if len(names) != 1:
        raise ValueError("Missing or ambiguous explicit solution tensor")
    return names.pop()


async def review(identity: str, directory: Path) -> None:
    """Replay exactly the frozen calls in a fresh local state, then grade independently."""
    plan = verify_plan(identity)
    task = next(t for t in plan["tasks"] if t["id"] == identity)
    source = OUTPUT / "raw/formal" / identity
    row = json.loads((source / "probe-result.json").read_text())
    assert row["error"]["message"] == "No reported or successfully stored solution" and row["D_complete"]
    name = reported_tensor((source / "answer.txt").read_text())
    assert name in json.loads((source / "final-tensors.json").read_text())["names"]
    from atsuite_sdk.abstract import registry
    from atsuite_sdk.state import get_state_runtime
    from benchmarks.ScientificComputation.langgraph_agent.graph import numeric_equal
    from benchmarks.ScientificComputation.nodes.tensor_workspace.implementation import tensor_workspace

    runtime = get_state_runtime()
    assert runtime.runtime == "mcp" and runtime.root == directory / "session"
    os.environ["ATSUITE_SCIENTIFIC_PROBLEMS"] = str(OUTPUT / "raw/scientific/inputs")
    calls = [e for e in events(source / "trace/events.jsonl") if e["kind"] == "tool"]
    for call in calls:
        assert call["error"] is None
        actual = await asyncio.to_thread(registry.functions[call["tool_name"]].execute_from_dict,
                                        {**call["args"], "uid": identity})
        assert numeric_equal(actual, call["result"]), call["tool_name"]
    with runtime.execution("benchmarks.ScientificComputation.nodes.tensor_workspace.implementation", identity, "r"):
        actual = tensor_workspace.load(name)
    verification = task["definition"]["verification"]
    if "input_npz" in verification:
        with np.load(verification["input_npz"], allow_pickle=False) as data:
            matrix, rhs = data["A"], data["B"]
    else:
        matrix, rhs = np.asarray(verification["matrix"]), np.asarray(verification["rhs"])
    reference = np.linalg.solve(matrix, rhs)
    ok = actual.shape == reference.shape and np.allclose(actual, reference, rtol=1e-7, atol=1e-9) and np.allclose(matrix @ actual, rhs, rtol=1e-7, atol=1e-9)
    np.savez_compressed(directory / "solution.npz", solution=actual)
    write(directory / "review.json", {"task": identity, "original_business_passed": row["success"],
        "original_error": row["error"], "effective_business_passed": bool(ok), "solution_tensor": name,
        "relative_residual": float(np.linalg.norm(matrix @ actual - rhs) / np.linalg.norm(rhs)),
        "tool_calls_replayed": len(calls), "tool_outputs_match": True, "model_calls": 0,
        "basis": "Explicit JSON was already present in original prose. Exact frozen Tool calls replayed in fresh local state; independent solve and residual verified. Original tensor values were not archived by the failed validator.",
        "source_receipt_sha256": digest(source / "probe-result.json"), "reviewer_sha256": digest(Path(__file__))})


async def run() -> None:
    """Keep compatibility reviews outside the captured measurements and raw results."""
    plan = verify_plan()
    for task in plan["tasks"]:
        source = OUTPUT / "raw/formal" / task["id"]
        if not (source / "probe-result.json").exists():
            continue
        row = json.loads((source / "probe-result.json").read_text())
        if (row.get("error") or {}).get("message") != "No reported or successfully stored solution":
            continue
        try:
            reported_tensor((source / "answer.txt").read_text())
        except ValueError:
            continue
        directory = OUTPUT / "grading-reviews" / task["id"]
        if (directory / "review.json").exists():
            continue
        assert not directory.exists(), "Inspect unfinished review"
        directory.mkdir(parents=True)
        with (directory / "worker.log").open("w") as log:
            child = await asyncio.create_subprocess_exec(sys.executable, "-m", "experiments.e3.review_scientific_answers",
                "worker", "--identity", task["id"], "--directory", str(directory), cwd=ROOT,
                stdout=log, stderr=asyncio.subprocess.STDOUT,
                env={**os.environ, "ATSUITE_RUNTIME": "mcp", "PROVIDER": "", "ATSUITE_SESSION_ROOT": str(directory / "session"),
                     "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
            await child.wait()
        assert child.returncode == 0, str(directory)
        print((directory / "review.json").read_text(), flush=True)


def summarize() -> None:
    """Publish reviewed grading explicitly, retaining each original verdict unchanged."""
    summary = collect()
    rows = [json.loads(line) for line in (OUTPUT / "attempts.jsonl").read_text().splitlines()]
    reviews = 0
    for row in rows:
        row["original_grading_business_passed"] = row["business_passed"]
        review_path = OUTPUT / "grading-reviews" / row["task"] / "review.json"
        row["grading_review"] = str(review_path.relative_to(OUTPUT)) if review_path.exists() else None
        if review_path.exists():
            review = json.loads(review_path.read_text())
            assert review["source_receipt_sha256"] == digest(OUTPUT / "raw/formal" / row["task"] / "probe-result.json")
            row["business_passed"] = review["effective_business_passed"]
            row["relative_residual"] = review["relative_residual"]
            reviews += 1
            if row["atg_exported"]:
                directory = OUTPUT / row["directory"]
                shutil_source = review_path.parent / "solution.npz"
                import shutil

                shutil.copyfile(shutil_source, directory / "solution.npz")
                spec = json.loads((directory / "replay.json").read_text())
                spec["grading_review"] = review
                spec["effective_business_passed"] = row["business_passed"]
                spec["solution_artifact_source"] = "exact frozen Tool replay for grading review"
                write(directory / "replay.json", spec)
    (OUTPUT / "attempts.jsonl").write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write_csv(OUTPUT / "measurements/requests.csv", rows)
    summary.update(original_grading_passed=summary["passed"], passed=sum(row["business_passed"] for row in rows),
                   answer_parser_compatibility_reviews=reviews, review_model_calls=0)
    write(OUTPUT / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'worker', 'summarize'])
    parser.add_argument('--identity'); parser.add_argument('--directory', type=Path)
    args = parser.parse_args()
    if args.action == 'worker': asyncio.run(review(args.identity, args.directory))
    elif args.action == 'run': asyncio.run(run())
    else: summarize()
