"""Capture exactly the current Codex official Retail tasks with native DeepSeek Harness."""

import argparse
import asyncio
import copy
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from experiments.e3 import capture_codex_deepseek as shared
from experiments.e3 import capture_deepseek_harness as dsh
from experiments.e3.capture_model import write
from experiments.e3.codex_bailian_capture import TimedTools
from experiments.e3.manifest import digest
from experiments.e3.prepare_workload_71 import PILOT

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "traces/deepseek-harness/deepseek-v4.1-flash/retail-official61/2026-11-11"
DATASET = ROOT / "traces/datasets/combined-203-v1/plan.json"


class OfficialTimedTools(TimedTools):
    """Use the same pinned tau2 substring termination rule as current Codex."""

    async def speak(self, message):
        reply = await super().speak(message)
        self.user_stopped = self.user_stopped or any(t in reply['message'] for t in
            ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###"))
        return reply


def configure() -> None:
    """Reuse native DSH and original business validators, with an isolated output."""
    dsh.OUTPUT = OUTPUT
    dsh.configure()
    shared.TimedTools = OfficialTimedTools


def prepare() -> None:
    """Seal all 61 unmodified task definitions and current producing sources."""
    if OUTPUT.exists():
        raise FileExistsError("Preserve existing attempts: " + str(OUTPUT))
    tasks = [copy.deepcopy(t) for t in json.loads(DATASET.read_text())["tasks"] if t["workload"] == "Retail"]
    assert len(tasks) == len({t['id'] for t in tasks}) == 61
    assert all(t['id'].startswith('retail-official-') and not t['derived'] for t in tasks)
    reference_path = ROOT / "results/e3-codex-deepseek-official142-20261109/plan.json"
    reference = json.loads(reference_path.read_text())
    sources = [ROOT / "experiments/e3" / (n + '.py') for n in (
        'capture_deepseek_retail61', 'capture_deepseek_harness', 'capture_codex_deepseek', 'deepseek_harness_timing',
        'codex_gpt_oss', 'bailian_probe', 'codex_bailian_capture', 'workload_pilot', 'pilot_tools',
        'plot_codex_bailian', 'export_codex_deepseek', 'convert_codex_traces', 'capture_official_142_v2')]
    sources += [DATASET, reference_path, dsh.INSTALL / 'package-lock.json']
    sources += sorted((dsh.INSTALL / 'node_modules/@deepseek-ai/dsh/lib').glob('*.js'))
    sources += sorted((PILOT / 'sources/tau2-bench/src/tau2/domains/retail').glob('*.py'))
    sources += [PILOT / 'sources/tau2-bench/data/tau2/domains/retail' / n for n in ('db.json', 'policy.md')]
    sources += [PILOT / 'sources/tau2-bench/src/tau2/user' / n for n in ('guidelines.py', 'user_simulator.py')]
    sources += [ROOT / 'atsuite_sdk' / n for n in ('state.py', 'abstract.py')]
    version = json.loads((dsh.INSTALL / 'node_modules/@deepseek-ai/dsh/package.json').read_text())['version']
    plan = {'harness': dsh.HARNESS, 'model': dsh.MODEL, 'api_model': 'deepseek-flash',
        'api_base_url': 'https://api.deepseek.com/anthropic', 'api_key_env': 'DEEPSEEK_API_KEY',
        'model_settings': {'thinking': 'enabled', 'reasoning_effort': 'high', 'max_tokens': 8192},
        'harness_version': version, 'harness_profile': 'sdk-minimal with benchmark MCP tools only',
        'retail_user_model': reference['retail_user_model'], 'measurement': reference['measurement'],
        'tasks': tasks, 'expected_tasks': 61, 'concurrency': 6, 'scientific_concurrency': 0, 'preflight': [],
        'attempts_per_task': 1, 'dataset_revision': 'retail-official61-v1',
        'runtime': 'Host independent processes; one resident MCP session per task; no cloud tools.',
        'grading': 'Original official Retail DB/action/information checks and tau2 substring termination.',
        'attempt_policy': 'One original attempt per task. Preserve business failures and incomplete attempts; no score retries.',
        'dataset_plan_sha256': digest(DATASET), 'files': {str(p): digest(p) for p in sources}}
    (OUTPUT / 'raw').mkdir(parents=True)
    write(OUTPUT / 'raw/plan.json', plan)
    write(OUTPUT / 'raw/seal.json', {'plan_sha256': digest(OUTPUT / 'raw/plan.json')})
    for p in sources:
        target = OUTPUT / 'producer-source' / (p.relative_to(ROOT) if p.is_relative_to(ROOT) else Path('dsh-install') / p.relative_to(dsh.INSTALL))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    write(OUTPUT / 'manifest.json', {'schema_version': 1, 'harness': dsh.HARNESS, 'model': dsh.MODEL,
        'dataset': plan['dataset_revision'], 'tasks': 61, 'workloads': {'Retail': 61}, 'capture_status': 'prepared',
        'harness_version': version, 'raw_directory': 'raw', 'captures_directory': 'captures',
        'attempt_index': 'attempts.jsonl', 'contains_retries': False, 'concurrency': 6,
        'api_provider': 'DeepSeek official platform', 'api_base_url': plan['api_base_url'], 'api_model': plan['api_model'],
        'tool_environment': plan['runtime'], 'format': 'atsuite-atg-v1-with-native-evidence',
        'matched_codex_dataset': str(DATASET.relative_to(ROOT / 'traces')), 'matched_tasks_sha256': digest(DATASET)})
    (OUTPUT / 'attempts.jsonl').write_text('')
    catalog_path = ROOT / 'traces/catalog.json'
    catalog = json.loads(catalog_path.read_text())
    catalog['runs'].append({'harness': dsh.HARNESS, 'model': dsh.MODEL, 'dataset': plan['dataset_revision'],
        'manifest': str((OUTPUT / 'manifest.json').relative_to(ROOT / 'traces')), 'capture_status': 'prepared',
        'tasks': 61, 'default_selection': True})
    write(catalog_path, catalog)
    print(json.dumps({'prepared': 61, 'output': str(OUTPUT), 'harness_version': version}), flush=True)


async def worker(identity: str) -> None:
    """Run one original native DSH attempt and retain the full API/tool ledgers."""
    configure()
    await dsh.worker(identity)


def collect() -> dict:
    """Audit and export both successes and failures without new model calls."""
    configure()
    result = dsh.collect()
    manifest_path = OUTPUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    rows = [json.loads(s) for s in (OUTPUT / 'attempts.jsonl').read_text().splitlines()]
    manifest.update(tasks=61, completed=len(rows), passed=sum(r['business_passed'] for r in rows),
        complete_traces=sum(r['capture_complete'] for r in rows), contains_retries=False)
    write(manifest_path, manifest)
    return result


async def run(limit: int | None) -> None:
    """Continue unstarted tasks only; keep failed original attempts as evidence."""
    configure()
    plan = shared.verify_plan()
    expected = [t for t in json.loads(DATASET.read_text())['tasks'] if t['workload'] == 'Retail']
    assert plan['tasks'] == expected
    pending = [t for t in plan['tasks'] if not (OUTPUT / 'raw/formal' / t['id'] / 'probe-result.json').exists()]
    if limit:
        pending = pending[:limit]
    semaphore, stop = asyncio.Semaphore(plan['concurrency']), asyncio.Event()

    async def launch(task):
        async with semaphore:
            if stop.is_set():
                return
            folder = OUTPUT / 'raw/formal' / task['id']
            try:
                assert not (folder / 'started.json').exists(), 'Preserve interrupted attempt: ' + str(folder)
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / 'worker.log').open('w') as log:
                    child = await asyncio.create_subprocess_exec(sys.executable, '-m', __spec__.name, 'worker', '--identity', task['id'],
                        cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, 'ATSUITE_RUNTIME': 'mcp', 'PROVIDER': '', 'DASHSCOPE_API_KEY': '',
                            'ATSUITE_SESSION_ROOT': str(folder / 'session'), 'OPENBLAS_NUM_THREADS': '2', 'OMP_NUM_THREADS': '2'})
                    await child.wait()
                assert child.returncode == 0 and (folder / 'probe-result.json').exists(), str(folder)
                row = json.loads((folder / 'probe-result.json').read_text())
                calls = dsh.events(folder / 'api/llm-api-calls.jsonl')
                if any(c.get('http_status') in (400, 401, 403, 404) for c in calls):
                    raise RuntimeError('API configuration gate failed: ' + str(folder))
                if 'Incomplete logical state observation' in str(row.get('error')):
                    raise RuntimeError('State observation gate failed: ' + str(folder))
                rows = [json.loads(p.read_text()) for p in (OUTPUT / 'raw/formal').glob('*/probe-result.json')]
                write(OUTPUT / 'status.json', {'planned': 61, 'completed': len(rows), 'passed': sum(r['success'] for r in rows),
                    'complete_api_captures': sum(r['D_complete'] for r in rows), 'updated_utc': datetime.now(UTC).isoformat()})
                print(json.dumps({'task': task['id'], 'passed': row['success'], 'capture_complete': row['D_complete'], 'error': row['error']}), flush=True)
            except Exception:
                stop.set()
                raise

    outcomes = await asyncio.gather(*(launch(t) for t in pending), return_exceptions=True)
    errors = [str(r) for r in outcomes if isinstance(r, BaseException)]
    collect()
    if errors:
        raise RuntimeError('; '.join(errors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'worker', 'collect'])
    parser.add_argument('--identity')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'collect':
        collect()
    else:
        asyncio.run(worker(args.identity) if args.action == 'worker' else run(args.limit))
