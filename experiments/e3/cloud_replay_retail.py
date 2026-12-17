"""Replay the new successful Retail captures and replace the old Retail plot cohort."""

import argparse
import copy
import csv
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from experiments.e3.cloud_replay import MODELS, PROVIDERS, ROOT, measure, write
from experiments.e3.cloud_replay_report import collect, report, threshold
from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import COLORS, LABELS, load_rows

PREVIOUS = ROOT / "results/e3-codex-cloud-success-20261109"
OUTPUT = ROOT / "results/e3-codex-cloud-retail-new-20261109"
IMAGE = "e3-codex-retail:20261109"
DATASETS = {MODELS[0]: "retail-official61-qwen-passed-v1", MODELS[1]: "combined-203-v1"}


def prepare() -> dict:
    """Seal exactly the 55 Qwen and 61 DeepSeek successful Retail traces."""
    if (OUTPUT / "selection.json").exists():
        raise FileExistsError("Preserve the existing sealed selection")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, evidence = [], {}
    for model, dataset in DATASETS.items():
        selected, _, files = load_rows(ROOT / "traces/catalog.json", "codex", model, dataset)
        selected = [r for r in selected if r["workload"] == "Retail"]
        assert len(selected) == (55 if model == MODELS[0] else 61)
        rows.extend({**r, "key": model + "--" + r["task"]} for r in selected)
        evidence.update(files)
    context = OUTPUT / "compact-image"
    (context / "replay").mkdir(parents=True)
    specs = {}
    base = PREVIOUS / "compact-image"
    for row in rows:
        source = Path(row["directory"])
        spec = json.loads((source / "replay.json").read_text())
        assert spec["initial_state"]["kind"] == "retail_db"
        database = (source / spec["initial_state"]["file"]).resolve()
        assert digest(database) == digest(base / "replay/retail-db.json")
        evidence[str(database)] = digest(database)
        specs[row["key"]] = spec
    write(context / "replay/tasks.json", specs)
    deployments = json.loads((PREVIOUS / "deployments.json").read_text())
    base_id = deployments["Retail:ali_fc"]["image_id"]
    actual = subprocess.check_output(["docker", "image", "inspect", "e3-codex-replay:20261109-final",
                                      "--format", "{{.Id}}"], text=True).strip()
    assert actual == base_id
    (context / "Dockerfile").write_text("FROM e3-codex-replay:20261109-final\nCOPY replay/tasks.json /app/replay/tasks.json\n"
                                       "COPY cloud_replay_tools.py /app/cloud_replay_tools.py\n")
    for name in ("cloud_replay_tools.py", "atsuite_sdk/state.py"):
        target = context / name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(base / name, target)
    shutil.copy2(ROOT / "experiments/e3/cloud_replay_tools.py", context / "cloud_replay_tools.py")
    producer = OUTPUT / "producer-source"
    producer.mkdir()
    for name in ("cloud_replay_retail.py", "cloud_replay.py", "cloud_replay_report.py", "cloud_replay_tools.py"):
        shutil.copy2(ROOT / "experiments/e3" / name, producer / name)
    selection = {"rows": rows, "source_sha256": evidence, "counts": dict(Counter(r["model"] for r in rows)),
                 "cloud_replays_planned": 232, "model_calls": 0, "base_image_id": base_id,
                 "policy": "Only new successful complete Retail traces; original waits, real tools, exact output/final DB checks. No model calls."}
    write(OUTPUT / "selection.json", selection)
    write(OUTPUT / "selection-seal.json", {"selection_sha256": digest(OUTPUT / "selection.json"),
          "payload_sha256": digest(context / "replay/tasks.json"),
          "source_sha256": {str(p): digest(p) for p in producer.iterdir()}})
    return {"traces": len(rows), "executions": 232, "counts": selection["counts"]}


def deploy(*, output: Path = OUTPUT, image_tag: str = IMAGE,
           workload: str = "Retail", prefix: str = "e3retail2") -> dict:
    """Clone the two previous workload functions with an isolated task payload."""
    from alibabacloud_fc20230330 import models
    from atsuite.ali.ali import Ali
    from atsuite.ali.sls import AliSLS

    image_id = subprocess.check_output(["docker", "image", "inspect", image_tag, "--format", "{{.Id}}"], text=True).strip()
    image = os.environ["DOCKERHUB_NAME"] + ":" + prefix + "-" + image_id.split(":")[1][:16]
    subprocess.run(["docker", "tag", image_id, image], check=True)
    subprocess.run(["docker", "push", image], check=True)
    client = Ali().get_fc_client()
    previous = json.loads((PREVIOUS / "deployments.json").read_text())
    sls = AliSLS(project=os.environ.get("ATSUITE_ALI_SLS_PROJECT", "atsuite"),
                 location=os.environ.get("ATSUITE_ALI_SLS_LOCATION", "us-east-1"))
    path = output / "deployments.json"
    deployments = json.loads(path.read_text()) if path.exists() else {}
    for provider in PROVIDERS:
        key = workload + ":" + provider
        old = previous[key]
        source = client.get_function(old["name"], models.GetFunctionRequest()).body
        assert source.cpu == old["cpu"] and source.memory_size == old["memory_mb"]
        assert source.custom_container_config.image == old["image"]
        name = prefix + ("-fc-function" if provider == "ali_fc" else "-session-mcp")
        env = dict(source.environment_variables)
        env.update(ATSUITE_STATE_SERVICE=name, ATSUITE_MCP_NAME=name)
        container = copy.deepcopy(source.custom_container_config)
        container.image = image
        kwargs = dict(runtime=source.runtime, cpu=source.cpu, memory_size=source.memory_size,
                      disk_size=source.disk_size, timeout=source.timeout,
                      instance_concurrency=source.instance_concurrency, custom_container_config=container,
                      environment_variables=env, log_config=models.LogConfig(project=sls.project, logstore=name,
                          enable_instance_metrics=True, enable_request_metrics=True))
        if provider == "ali_agentrun":
            kwargs.update(session_affinity=source.session_affinity,
                          instance_isolation_mode=source.instance_isolation_mode,
                          session_affinity_config=source.session_affinity_config)
        trigger = name + "-trigger"
        if key in deployments:
            client.update_function(name, models.UpdateFunctionRequest(body=models.UpdateFunctionInput(**kwargs)))
        else:
            sls.create_logstore(name)
            client.create_function(models.CreateFunctionRequest(body=models.CreateFunctionInput(function_name=name, **kwargs)))
            client.create_trigger(name, models.CreateTriggerRequest(body=models.CreateTriggerInput(trigger_name=trigger,
                trigger_type="http", trigger_config=json.dumps({"authType": "anonymous", "disableURLInternet": False,
                                                               "methods": ["GET", "POST", "PUT", "DELETE"]}))))
        endpoint = client.get_trigger(name, trigger).body.http_trigger.url_internet
        deployments[key] = {**old, "name": name, "endpoint": endpoint, "logstore": name,
                            "project": sls.project, "image": image, "image_id": image_id,
                            "cloned_from": old["name"]}
        write(path, deployments)
    deadline = time.monotonic() + 900
    while True:
        ready = {}
        for deployment in deployments.values():
            function = client.get_function(deployment["name"], models.GetFunctionRequest()).body
            ready[deployment["name"]] = {"state": function.state, "reason": function.state_reason,
                                         "update": function.last_update_status}
        if any(r["state"] == "Failed" or r["update"] == "Failed" for r in ready.values()):
            raise RuntimeError("Cloud function preparation failed: " + str(ready))
        if all(r["state"] == "Active" and r["update"] in {None, "Successful"} for r in ready.values()):
            write(output / "cloud-ready.json", ready)
            break
        if time.monotonic() > deadline:
            raise TimeoutError("Cloud image is still pending")
        time.sleep(5)
    return {k: {field: v[field] for field in ("name", "image", "cpu", "memory_mb", "disk_mb")}
            for k, v in deployments.items()}


def run(phase: str, concurrency: int) -> dict:
    """Replay this sealed cohort; stop admission if any cloud output differs."""
    selection = json.loads((OUTPUT / "selection.json").read_text())
    seal = json.loads((OUTPUT / "selection-seal.json").read_text())
    assert digest(OUTPUT / "selection.json") == seal["selection_sha256"]
    assert digest(OUTPUT / "compact-image/replay/tasks.json") == seal["payload_sha256"]
    for filename, expected in {**selection["source_sha256"], **seal["source_sha256"]}.items():
        assert digest(Path(filename)) == expected, filename
    rows = selection["rows"]
    assert len(rows) == len({r["key"] for r in rows}) == 116
    assert all(r["business_passed"] and r["capture_complete"] and r["workload"] == "Retail" for r in rows)
    if phase == "preflight":
        rows = [max((r for r in rows if r["model"] == model), key=lambda r: r["tool_calls"]) for model in MODELS]
        read_only = [r for r in selection["rows"] if r["task"] == "retail-official-24"]
        assert len(read_only) == 2
        for row in read_only:
            spec = json.loads((Path(row["directory"]) / "replay.json").read_text())
            assert all(b["access"] != "rw" for b in spec["tool_bindings"].values())
        rows += read_only
    else:
        checked = json.loads((OUTPUT / "preflight/summary.json").read_text())
        assert checked["planned"] == checked["passed"] == checked["completed"] == 8
    destination = OUTPUT / phase
    destination.mkdir(exist_ok=False)
    deployments = json.loads((OUTPUT / "deployments.json").read_text())
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        jobs = [pool.submit(measure, row, provider, deployments["Retail:" + provider], destination,
                            skip_waits=phase == "preflight") for row in rows for provider in PROVIDERS]
        outcomes = []
        for job in as_completed(jobs):
            result = job.result()
            outcomes.append(result)
            print(json.dumps({k: result.get(k) for k in ("key", "provider", "success", "latency_s", "error")}), flush=True)
            write(destination / "status.json", {"planned": len(jobs), "completed": len(outcomes),
                  "passed": sum(r["success"] for r in outcomes)})
            if not result["success"]:
                for future in jobs:
                    future.cancel()
                break
    outcomes = [json.loads(p.read_text()) for p in destination.glob("*/*/result.json")]
    summary = {"planned": len(rows) * 2, "completed": len(outcomes), "passed": sum(r["success"] for r in outcomes),
               "skip_waits": phase == "preflight", "model_calls": 0}
    write(destination / "summary.json", summary)
    return summary


def merge_rows(previous: list[dict], new: list[dict]) -> list[dict]:
    """Replace every old Retail point, keeping the other workloads unchanged."""
    assert len(new) == 116 and all(r["workload"] == "Retail" for r in new)
    rows = [r for r in previous if r["workload"] != "Retail"] + new
    assert len(rows) == len({r["key"] for r in rows}) == 394
    return rows


def combine() -> dict:
    """Reprice attributable original receipts, combining only the selected cohorts."""
    old_seal = json.loads((PREVIOUS / "result-seal.json").read_text())
    assert digest(PREVIOUS / "selection.json") == old_seal["source_selection_sha256"]
    for name, expected in old_seal["files"].items():
        assert digest(PREVIOUS / name) == expected, name
    old_selection = json.loads((PREVIOUS / "selection.json").read_text())
    new_selection = json.loads((OUTPUT / "selection.json").read_text())
    selected = merge_rows(old_selection["rows"], new_selection["rows"])
    new_summary = json.loads((OUTPUT / "formal/report/summary.json").read_text())
    assert new_summary["paired_traces"] == 116 and new_summary["priced_executions"] == 232
    combined = OUTPUT / "combined"
    (combined / "formal/native").mkdir(parents=True, exist_ok=True)
    deployments, provenance = {}, {}
    for origin, include_retail in ((PREVIOUS, False), (OUTPUT, True)):
        source_deployments = json.loads((origin / "deployments.json").read_text())
        for key, deployment in source_deployments.items():
            if key.startswith("Retail:") != include_retail:
                continue
            deployments[key] = deployment
            native = origin / "formal/native" / (deployment["name"] + ".json")
            target = combined / "formal/native" / native.name
            if not target.exists():
                target.symlink_to(native)
            provenance[str(native)] = digest(native)
        for receipt in (origin / "formal").glob("*/*/result.json"):
            row = json.loads(receipt.read_text())
            if (row["workload"] == "Retail") != include_retail:
                continue
            target = combined / "formal" / row["key"] / row["provider"]
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                target.symlink_to(receipt.parent)
            provenance[str(receipt)] = digest(receipt)
    write(combined / "deployments.json", deployments)
    write(combined / "selection.json", {"rows": selected, "source_sha256": provenance,
          "policy": "Replace old Retail with new Qwen55/DeepSeek61; keep prior successful Filesystem and ScientificComputation cloud measurements."})
    if not (combined / "compact-image").exists():
        (combined / "compact-image").symlink_to(OUTPUT / "compact-image")
    summary = report(combined, "formal")
    assert summary["paired_traces"] == 394 and summary["priced_executions"] == 788
    destination = combined / "formal/report"
    with (destination / "paired.csv").open() as stream:
        rows = [{**r, **{k: float(r[k]) for k in ("D_llm_s", "S_total_MiB", "rho_MiB_s")}}
                for r in csv.DictReader(stream)]
    scatter(rows, destination)
    write(OUTPUT / "result-seal.json", {"new_pairs": 116, "combined_pairs": 394,
          "selection_sha256": digest(OUTPUT / "selection.json"),
          "files": {str(p.relative_to(OUTPUT)): digest(p) for base in (OUTPUT / "formal", combined / "formal/report")
                    for p in base.rglob("*") if p.is_file()}})
    return summary


def scatter(rows: list[dict], output: Path) -> None:
    """Draw the requested S-versus-D panel with platform winner outlines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator

    fit = threshold(rows)
    winners = {"ali_fc": "#df7b19", "ali_agentrun": "#007d78"}
    with plt.rc_context({"font.size": 12, "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(10.5, 6.5))
        for model, marker in zip(MODELS, ["o", "^"]):
            for workload, color in COLORS.items():
                for winner, edge in winners.items():
                    group = [r for r in rows if (r["model"], r["workload"], r["winner"]) == (model, workload, winner)]
                    if group:
                        ax.scatter([r["D_llm_s"] for r in group], [r["S_total_MiB"] for r in group],
                                   c=color, marker=marker, edgecolors=edge, linewidths=1.3, s=45, alpha=.85)
        xs = [min(r["D_llm_s"] for r in rows), max(r["D_llm_s"] for r in rows)]
        ax.plot(xs, [x * fit["rho_MiB_s"] for x in xs], "--", color="#555555", linewidth=1.1)
        ax.set(xscale="log", yscale="log", xlabel="D: original LLM API time (s)",
               ylabel="S: original logical reads + writes (MiB)")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=[1, 2, 3, 5]))
        ax.grid(linestyle=":", alpha=.4)
        handles = [Line2D([], [], marker="s", ls="", color=c, label=LABELS[w]) for w, c in COLORS.items()]
        handles += [Line2D([], [], marker=m, ls="", color="#666666", label=model) for model, m in zip(MODELS, ["o", "^"])]
        handles += [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=c,
                           markeredgewidth=1.5, label="FC cheaper" if w == "ali_fc" else "Session cheaper")
                    for w, c in winners.items()]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
        fig.subplots_adjust(top=.76, bottom=.12, left=.12, right=.98)
        for suffix in ("png", "svg", "pdf"):
            fig.savefig(output / ("state_vs_llm_cost_winners." + suffix), dpi=220)
        plt.close(fig)
    svg = (output / "state_vs_llm_cost_winners.svg").read_text()
    svg = svg[svg.index("<svg"):]
    (output / "state_vs_llm_cost_winners.html").write_text('<!doctype html><html><head><meta charset="utf-8">'
        '<style>body{margin:0}svg{display:block;width:100%;height:auto}</style></head><body>' + svg + '</body></html>')


def main() -> None:
    """Run an explicit stage, preserving the prior experiment and model traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "deploy", "preflight", "formal", "collect", "report", "combine"])
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    if args.action == "prepare":
        result = prepare()
    elif args.action == "deploy":
        result = deploy()
    elif args.action in {"preflight", "formal"}:
        result = run(args.action, args.concurrency)
    elif args.action == "collect":
        result = collect(OUTPUT, "formal")
    elif args.action == "report":
        result = report(OUTPUT, "formal")
    else:
        result = combine()
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
