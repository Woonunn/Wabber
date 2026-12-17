"""Build 71 basic file transformations and 71 one-order transactions without inference."""

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from experiments.e3.capture_model import write
from experiments.e3.filesystem_validation import REVISION
from experiments.e3.manifest import digest
from experiments.e3.pilot_tools import source_imports
from experiments.e3.prepare_workload_71 import MCPMARK, PILOT, RETAIL, check_filesystem

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/e3-workload-easy-142"
TEMPLATE = "easy/file_context/uppercase"
FAMILIES = ("exchange_delivered_order_items", "modify_pending_order_items")
WORDS = "hello world agent tool session order status file read write model test simple text first second line item blue red small large user store book desk chair table data note page folder".split()


def fingerprint(value: object) -> str:
    """Hash structured task content independently of its display ID."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_contents(seed: int) -> dict[str, str]:
    """Generate five short ASCII files with one or two lines and a final newline."""
    rng = random.Random(seed)
    return {f"file_{i:02d}.txt": "".join(" ".join(rng.sample(WORDS, 3)) + "\n"
            for _ in range(1 + seed % 2)) for i in range(1, 6)}


def retail_candidates(db: dict) -> dict[str, list[dict]]:
    """Exclude branching, ambiguous variants, large orders and uncertain payment choices."""
    groups = {family: [] for family in FAMILIES}
    emails = Counter(user["email"].casefold() for user in db["users"].values())
    for order in db["orders"].values():
        if order["status"] not in ("delivered", "pending") or len(order["items"]) > 3 or not order["payment_history"]:
            continue
        user = db["users"][order["user_id"]]
        payment = order["payment_history"][0]["payment_method_id"]
        method = user["payment_methods"].get(payment, {})
        if method.get("source") not in ("credit_card", "paypal") or emails[user["email"].casefold()] != 1:
            continue
        family = FAMILIES[order["status"] == "pending"]
        item_counts = Counter(item["item_id"] for item in order["items"])
        for item in order["items"]:
            product = db["products"][item["product_id"]]
            if item_counts[item["item_id"]] != 1 or len(product["variants"]) > 32 or len(item["options"]) > 4:
                continue
            variants = list(product["variants"].values())
            for target in variants:
                if (not target["available"] or target["item_id"] == item["item_id"]
                        or target["options"] == item["options"] or len(target["options"]) > 4):
                    continue
                if sum(v["available"] and v["options"] == target["options"] for v in variants) != 1:
                    continue
                groups[family].append({"family": family, "order_id": order["order_id"],
                    "user_id": order["user_id"], "item_id": item["item_id"],
                    "new_item_id": target["item_id"], "payment_method_id": payment})
    return groups


def select_retail(groups: dict[str, list[dict]], count: int = 71) -> list[dict]:
    """Balance the two tested operation types and use a different order for every case."""
    if count <= 0:
        raise ValueError("Task count must be positive")
    selected, seen = [], set()
    for index, family in enumerate(FAMILIES):
        quota = count // 2 + (index == 0 and count % 2)
        if not quota:
            continue
        choices = []
        for candidate in sorted(groups[family], key=lambda c: fingerprint(["easy-142-v1", c])):
            if candidate["order_id"] not in seen:
                seen.add(candidate["order_id"])
                choices.append(candidate)
                if len(choices) == quota:
                    break
        if len(choices) != quota:
            raise ValueError("Not enough distinct simple orders for " + family)
        selected.extend(choices)
    return selected


def retail_task(candidate: dict, db: dict, index: int) -> dict:
    """Express the complete customer goal without revealing reference function arguments."""
    order = db["orders"][candidate["order_id"]]
    user = db["users"][candidate["user_id"]]
    item = next(item for item in order["items"] if item["item_id"] == candidate["item_id"])
    target = db["products"][item["product_id"]]["variants"][candidate["new_item_id"]]
    verb = "exchange" if candidate["family"] == FAMILIES[0] else "change"
    request = (f"For my {order['status']} order {order['order_id']}, {verb} only the {item['name']} "
        f"with current options {json.dumps(item['options'], sort_keys=True)} for the same product with exactly "
        f"these options: {json.dumps(target['options'], sort_keys=True)}. Leave all other items and orders "
        "unchanged. Use the original payment method for any price difference.")
    identity = f"retail-easy-{index:03d}"
    official = {"id": identity, "description": {"purpose": "One order, one item, one transaction; no additional goals."},
        "user_scenario": {"persona": None, "instructions": {
            "domain": "retail", "reason_for_call": request,
            "known_info": f"My name is {user['name']['first_name']} {user['name']['last_name']}. My email is {user['email']}. My order is {order['order_id']}.",
            "unknown_info": None,
            "task_instructions": "Be concise and cooperative. State your complete request, order number and email in your first message. Do not add goals or change your mind. Accept the quoted price difference using the original payment method when asked for explicit confirmation. After successful completion is reported, end the conversation."}},
        "initial_state": None, "evaluation_criteria": {"actions": [{"action_id": identity + "-action",
            "name": candidate["family"], "arguments": {"order_id": order["order_id"],
                "item_ids": [candidate["item_id"]], "new_item_ids": [candidate["new_item_id"]],
                "payment_method_id": candidate["payment_method_id"]}}],
            "communicate_info": [], "nl_assertions": None, "reward_basis": ["DB"]}}
    return {"id": identity, "workload": "Retail", "derived": True, "official_task": official,
            "source_task_id": None, "source_split": "synthetic-easy-v1", "source_order_id": order["order_id"],
            "mutation_family": [candidate["family"]], "scenario_sha256": fingerprint(official["user_scenario"])}


def prepare(output: Path = OUTPUT) -> None:
    """Publish independent manifests and verify all references locally before sealing them."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Keep the existing dataset; choose a different output directory")
    output.mkdir(parents=True)
    grader = output / "filesystem/templates/uppercase/verify.py"
    grader.parent.mkdir(parents=True)
    source = MCPMARK / "tasks/filesystem" / TEMPLATE
    shutil.copyfile(source / "verify.py", grader)
    shutil.copyfile(source / "description.md", grader.with_name("description.md"))
    prompt = (source / "description.md").read_text() + "\nPreserve spaces and line breaks exactly; only change letter case."
    filesystem = []
    for index in range(1, 72):
        identity, seed = f"filesystem-easy-{index:03d}", 142000 + index
        inputs = output / "filesystem/inputs" / identity
        inputs.mkdir(parents=True)
        for name, text in file_contents(seed).items():
            (inputs / name).write_text(text)
        hashes = {p.name: digest(p) for p in sorted(inputs.iterdir())}
        check_filesystem(TEMPLATE, inputs, grader, output / "filesystem/checks" / (identity + ".log"))
        filesystem.append({"id": identity, "workload": "Filesystem", "derived": True, "seed": seed,
            "source_template": TEMPLATE, "prompt": prompt, "input_dir": str(inputs), "verify": str(grader),
            "grader_revision": REVISION, "upstream_verify_sha256": digest(source / "verify.py"),
            "input_file_count": 5, "input_bytes": sum(p.stat().st_size for p in inputs.iterdir()),
            "input_sha256": fingerprint(hashes),
            "offline_validation": {"unchanged_rejected": True, "witness_accepted": True, "corrupt_rejected": True}})
    assert len({t["input_sha256"] for t in filesystem}) == 71

    source_imports(PILOT)
    from tau2.data_model.tasks import Task
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.tools import RetailTools

    database = RetailDB.load(str(RETAIL / "db.json"))
    raw = database.model_dump(mode="json")
    chosen = select_retail(retail_candidates(raw))
    retail, audit = [], []
    for index, candidate in enumerate(chosen, 1):
        task = retail_task(candidate, raw, index)
        Task.model_validate(task["official_task"])
        toolkit = RetailTools(database.model_copy(deep=True))
        action = task["official_task"]["evaluation_criteria"]["actions"][0]
        assert getattr(toolkit.tools[action["name"]], "__mutates_state__", False)
        toolkit.tools[action["name"]](**action["arguments"])
        expected = toolkit.db.model_dump(mode="json")
        changed = [key for key in raw["orders"] if raw["orders"][key] != expected["orders"][key]]
        assert changed == [candidate["order_id"]] and expected["users"] == raw["users"] and expected["products"] == raw["products"]
        audit.append({"id": task["id"], "reference_action_valid": True, "changed_orders": changed,
                      "expected_db_sha256": fingerprint(expected), "noop_rejected": expected != raw})
        retail.append(task)
    assert len({t["scenario_sha256"] for t in retail}) == len({t["source_order_id"] for t in retail}) == 71
    (output / "retail").mkdir()
    write(output / "retail/replay-audit.json", audit)
    for domain, tasks in (("filesystem", filesystem), ("retail", retail)):
        write(output / domain / "tasks.json", {"workload": tasks[0]["workload"], "count": 71, "tasks": tasks})
        with (output / domain / "inventory.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "workload", "derived", "source_template", "input_bytes", "source_order_id", "mutation_family"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(tasks)

    calibration = ROOT / "results/e3-bailian-basic-probe-20261108/plan.json"
    settings = json.loads(calibration.read_text())
    sources = [Path(name) for name in settings["files"] if Path(name).is_relative_to(ROOT)
               and not Path(name).is_relative_to(ROOT / "results")]
    sources += [Path(__file__), RETAIL / "db.json", RETAIL / "policy.md", calibration,
        PILOT / "sources/tau2-bench/src/tau2/user/guidelines.py",
        ROOT / "results/e3-factorial-selection/filesystem-server/package-lock.json",
        ROOT / "results/e3-factorial-selection/filesystem-server/node_modules/@modelcontextprotocol/server-filesystem/dist/index.js",
        ROOT / "results/e3-factorial-selection/filesystem-server/node_modules/@modelcontextprotocol/server-filesystem/dist/lib.js"]
    sources += list((PILOT / "sources/tau2-bench/src/tau2/domains/retail").glob("*.py"))
    sources += [p for p in output.rglob("*") if p.is_file()]
    tasks = filesystem + retail
    random.Random(17).shuffle(tasks)
    plan = {"dataset_revision": "easy-142-v1", "tasks": tasks, "preflight": [],
        "model": "qwen3.5-27b", "api_base_url": settings["api_base_url"], "api_key_env": settings["api_key_env"],
        "model_settings": settings["model_settings"], "retail_user_model": settings["retail_user_model"],
        "codex_version": settings["codex_version"], "files": {str(p.resolve()): digest(p) for p in sources},
        "runtime": "Fresh resident MCP session per case, preserving state between tool calls; no per-call snapshot restore.",
        "derivation": "All 142 cases are explicitly derived. Filesystem: five short ASCII files, 1-2 lines each, conventional final newlines, original strict uppercase grader. Retail: one order (at most 3 items), one item changed, at most 32 product variants and 4 attributes, available unambiguous target, original non-gift-card payment, complete initial request.",
        "validation": "All 71 filesystem witness/corruption checks and 71 schema/reference-action replays passed locally. No model inference was performed; no full-dataset success claim.",
        "grading": "Filesystem contract-v2 and input integrity. Retail strict full DB equality; not a full official policy/dialogue score.",
        "counts": {"Filesystem": 71, "Retail": 71}, "api_calls_during_preparation": 0}
    write(output / "plan.json", plan)
    write(output / "seal.json", {"plan_sha256": digest(output / "plan.json")})
    print(json.dumps({"output": str(output), "counts": plan["counts"], "retail_families": dict(Counter(t["mutation_family"][0] for t in retail)), "api_calls": 0}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    prepare(parser.parse_args().output)
