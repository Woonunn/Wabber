"""Keep upstream fixtures intact and grade the contract written in each task."""

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

REVISION = "filesystem-contract-v2"


def corrected_verifier(template: str, source: str) -> str:
    """Accept any valid 30-character match, rather than an unstated longest-match rule."""
    if template == "standard/file_context/pattern_matching":
        old = '''            expected_start = expected_matches[filename]
            if start_pos != expected_start:
                print(f"❌ Incorrect match position for {filename}")
                print(f"   Expected: {expected_start}")
                print(f"   Found: {start_pos}")
                return False'''
        new = '''            reference = (test_dir / "large_file.txt").read_text()
            sample = reference[start_pos - 1:start_pos + 29]
            if start_pos < 1 or len(sample) != 30 or sample not in (test_dir / filename).read_text():
                print(f"❌ No 30-character match at position {start_pos} for {filename}")
                return False'''
        if source.count(old) != 1:
            raise ValueError("Upstream verifier changed; review the contract patch")
        source = source.replace(old, new)
    return source


def validate_filesystem(task: dict, workspace: Path) -> dict:
    """Run the pinned grader and compare retained/moved inputs with immutable originals."""
    checked = subprocess.run([sys.executable, task["verify"]], capture_output=True, text=True,
        env={**os.environ, "FILESYSTEM_TEST_DIR": str(workspace)}, timeout=60)
    inputs = {p.name: p.read_bytes() for p in Path(task["input_dir"]).iterdir() if p.is_file()}
    counts = Counter(inputs.values())
    duplicates = task["source_template"].endswith("/duplicates_searching")
    changed = []
    for name, content in inputs.items():
        target = workspace / ("duplicates" if duplicates and counts[content] > 1 else "") / name
        if target.is_symlink() or not target.is_file() or target.read_bytes() != content:
            changed.append(str(target.relative_to(workspace)))
    return {"ok": checked.returncode == 0 and not changed, "basis": REVISION,
            "upstream_grader_ok": checked.returncode == 0, "changed_or_missing_inputs": changed,
            "log": checked.stdout + checked.stderr}
