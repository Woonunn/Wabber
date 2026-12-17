"""Check official-first selection and intentional filesystem mutations."""

import json

from experiments.e3.capture_official_142 import validate_filesystem
from experiments.e3.prepare_official_142 import AUDIT, RETAIL, select_retail
from experiments.e3.capture_official_142_v2 import TOKENS, is_stop


def test_official_termination_accepts_tokens_inside_customer_text():
    for token in TOKENS:
        assert is_stop(token)
        assert is_stop("Thank you! " + token + " ")
    assert not is_stop("Please continue")


def test_retail_selection_preserves_originals_and_covers_read_only():
    tasks = json.loads((RETAIL / "tasks.json").read_text())
    audit = json.loads((AUDIT / "retail-reference-audit.json").read_text())
    chosen = select_retail(tasks, audit)
    lookup = {r["id"]: r for r in audit if r["error"] is None}
    assert len(chosen) == len({t["id"] for t in chosen}) == 71
    assert chosen == select_retail(tasks, audit)
    assert all(t is next(original for original in tasks if original["id"] == t["id"]) for t in chosen)
    assert {tuple(sorted(set(lookup[t["id"]]["mutators"]))) for t in chosen} == {
        tuple(sorted(set(r["mutators"]))) for r in lookup.values()
    }
    assert not {"64", "105"}.intersection(t["id"] for t in chosen)


def test_upstream_verifier_can_accept_legitimate_moves(tmp_path):
    grader = tmp_path / "verify.py"
    grader.write_text("from pathlib import Path\nimport os,sys\nsys.exit(0 if (Path(os.environ['FILESYSTEM_TEST_DIR'])/'moved.txt').read_text()=='original' else 1)\n")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "original.txt").write_text("original")
    (workspace / "original.txt").rename(workspace / "moved.txt")
    assert validate_filesystem({"verify": str(grader)}, workspace)["ok"]
    (workspace / "moved.txt").write_text("damaged")
    assert not validate_filesystem({"verify": str(grader)}, workspace)["ok"]
