"""Keep skipped-wait preflights and superseded attempts separate from the comparison."""

import csv
from collections import defaultdict
from dotenv import load_dotenv
from experiments.e3.cloud_v5 import OUT, ROOT, deployments, read, write
from experiments.e3.cloud_v5_cost import collect
from experiments.e3.cloud_replay_report import price
from experiments.e3.cloud_replay_aws import price_aws


def main():
    load_dotenv(ROOT / ".env")
    fx = read(ROOT / "results/e3-two-arm/initial-final/config.json")["routing"]["fx"]
    groups = defaultdict(list)
    ds = {cohort: deployments(cohort) for cohort in ("expanded", "base")}
    for phase in [*OUT.glob("check-*"), OUT / "preflight", OUT / "retry-evidence"]:
        for file in phase.glob("*/*/result.json"):
            row = read(file)
            cohort = row.get("cohort", "base")
            provider = row["provider"]
            dep = ds[cohort][row["workload"] + ":" + provider]
            if "basehigh" in phase.name:
                dep = read(OUT / ("high-" + provider + ".json"))
            if (file.parent / "deployment.json").exists():
                dep = read(file.parent / "deployment.json")
            groups[dep["name"], provider].append((file, row, dep, cohort))
    rows = []
    for (name, p), items in groups.items():
        pending = [
            r
            for f, r, d, c in items
            if not (f.parent / "cost.json").exists()
            or read(f.parent / "cost.json").get("total_cny") is None
        ]
        idx = {}
        if pending:
            try:
                idx = collect(name, items[0][2], p, pending, category="additional-native")
            except Exception:
                pass
        for f, r, d, c in items:
            path = f.parent / "cost.json"
            cost = read(path) if path.exists() else {}
            if cost.get("total_cny") is None and idx:
                try:
                    cost = (
                        price(r, d, idx)
                        if p.startswith("ali")
                        else price_aws(r, d, idx, fx)
                    )
                    write(path, cost)
                except (TypeError, AttributeError, KeyError, ValueError):
                    pass
            rows.append(
                {
                    "phase": f.relative_to(OUT).parts[0],
                    "task": r["task"],
                    "provider": p,
                    "cohort": c,
                    "success": r["success"],
                    "skipped_waits": r["skip_waits"],
                    "estimated_cny": cost.get("total_cny"),
                    "uid": r["uid"],
                    "receipt": str(f.relative_to(OUT)),
                }
            )
    temp = OUT / "additional-attempts.tmp"
    with temp.open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    temp.replace(OUT / "additional-attempts.csv")
    print("separate attempts", len(rows), flush=True)


if __name__ == "__main__":
    main()
