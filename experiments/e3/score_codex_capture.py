"""Score captured Codex answers; distinguish original evidence from numerical replay."""

import argparse
import asyncio
import importlib
import inspect
import json
import os
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from experiments.e3.manifest import digest

ROOT = Path(__file__).resolve().parents[2]


def calls_from(events: list[dict]) -> list[dict]:
    """Match completed native calls to their original start order."""
    completed = {e['item']['id']: e['item'] for e in events if e['type'] == 'item.completed'
                 and e.get('item', {}).get('type') == 'mcp_tool_call'}
    return [completed[e['item']['id']] for e in events if e['type'] == 'item.started'
            and e.get('item', {}).get('type') == 'mcp_tool_call' and e['item']['id'] in completed]


def payload(call: dict):
    """Unwrap the SDK envelope without treating a transport failure as evidence."""
    if call.get('error') or call.get('status') != 'completed':
        raise ValueError('Unsuccessful tool call: ' + call['tool'])
    result = call['result']
    structured = result.get('structured_content')
    if structured is None:
        content = result.get('content', [])
        if len(content) != 1 or content[0].get('type') != 'text':
            raise ValueError('Missing structured tool evidence')
        embedded = json.loads(content[0]['text'])
        structured = embedded.get('structuredContent') if isinstance(embedded, dict) else None
        if structured is None:
            return embedded
    value = structured['result']
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


class ReviewEvidence:
    def __init__(self, calls: list[dict], uid: str):
        self.runs = {}
        for call in calls:
            if call['arguments'].get('uid') != uid or call['tool'] not in {'repo_git_run_tests', 'repo_git_get_test_results'}:
                continue
            try:
                value = payload(call)
            except ValueError:
                continue
            if call['tool'] == 'repo_git_get_test_results':
                self.runs.update(value)
            else:
                self.runs[f"{value['pr_id']}:{value['ref']}:{value['suite']}"] = value

    async def call(self, name, args, key):
        assert name == 'repo_git_get_test_results'
        return {k: v for k, v in self.runs.items() if k.startswith(str(args['pr_id']) + ':')}


def scientific_replay(task: dict, answer: dict, calls: list[dict], uid: str, source: Path) -> dict:
    """Use the original business functions, then the unchanged independent validator."""
    from benchmarks.ScientificComputation.langgraph_agent.graph import numeric_equal, validate
    from benchmarks.ScientificComputation.nodes.tensor_workspace import implementation as impl
    from atsuite_sdk.abstract import registry

    os.environ['ATSUITE_SCIENTIFIC_PROBLEMS'] = str(source / 'runtime-inputs/scientific')
    impl.tensor_workspace = impl.TensorWorkspace()
    allowed = {t['name'] for t in task['tool_definitions']}
    mismatches, rejected = [], []
    for call in calls:
        name = call['tool']
        if name not in allowed or call['server'] != 'benchmark' or call['arguments'].get('uid') != uid:
            raise ValueError('Cannot faithfully replay an unexpected tool/server/uid')
        if call.get('status') != 'completed' or call.get('error'):
            try:
                inspect.signature(registry.functions[name].func).bind(**call['arguments'])
            except TypeError:
                rejected.append(call['id'])
                continue
            raise ValueError('Failed call may have changed state; replay cannot determine original effects')
        expected = payload(call)
        actual = json.loads(registry.functions[name].func(**call['arguments']))
        if not numeric_equal(actual, expected):
            mismatches.append(call['id'])
    class StoredTensor:
        async def call(self, name, args, key):
            assert name == 'scicom_view_tensor'
            return impl.scicom_view_tensor(**args)
    result = asyncio.run(validate(task, answer, StoredTensor()))
    result.update(replay_output_mismatches=mismatches, replayed_argument_rejections=rejected,
                  original_numeric_output_verified=False,
                  evidence='replayed original tool arguments against sealed inputs; original tensor values were not saved')
    result['ok'] = result['ok'] and not mismatches
    return result


def score_one(record: dict, source: Path, output: Path) -> dict:
    """Never change an answer or original capture to improve its score."""
    trace = Path(record['trace'])
    row = {"id": record['id'], "workload": record['workload'], "request_id": record['request_id'],
           "trace": str(trace), "answer_sha256": digest(trace / 'answer.txt'),
           "events_sha256": digest(trace / 'events.jsonl'), "manifest_sha256": digest(Path(record['manifest']))}
    try:
        task = next(t for t in json.loads(Path(record['manifest']).read_text())['tasks'] if t['task_id'] == record['task_id'])
        answer = json.loads((trace / 'answer.txt').read_text())
        if not isinstance(answer, dict):
            raise ValueError('Answer must be a JSON object')
        uid = json.loads((trace / 'result.json').read_text())['uid']
        calls = calls_from([json.loads(l) for l in (trace / 'events.jsonl').read_text().splitlines()])
        workload = record['workload']
        if workload == 'ScientificComputation':
            validation = scientific_replay(task, answer, calls, uid, source)
            row['status'] = 'replay_pass' if validation['ok'] else 'replay_fail'
            row['original_business_success'] = None
        else:
            module = importlib.import_module(f'benchmarks.{workload}.langgraph_agent.graph')
            evidence = ReviewEvidence(calls, uid) if workload == 'ClaudeCodeReview' else None
            validation = asyncio.run(module.validate(task, answer, evidence))
            row['status'] = 'pass' if validation['ok'] else 'fail'
            row['original_business_success'] = validation['ok']
            if evidence is not None:
                validation['recorded_test_runs'] = evidence.runs
        row['validation'] = validation
    except Exception as exc:
        row.update(status='unverified', original_business_success=None,
                   error={'type': type(exc).__name__, 'message': str(exc)})
    (output / 'requests' / (record['id'] + '.json')).write_text(json.dumps(row, indent=2) + '\n')
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, default=ROOT / 'results/e3-codex-luna/batch')
    parser.add_argument('--source', type=Path, default=ROOT / 'results/e3-three-workloads')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError('Positive worker count required')
    from experiments.e3.independent import prepared
    plan = prepared(args.source)
    index = json.loads((args.capture / 'capture-index.json').read_text())
    if len(index['captures']) != 213 or {r['id'] for r in index['captures']} != {t['id'] for t in plan['tasks']}:
        raise ValueError('Expected all 213 sealed requests')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'requests').mkdir()
    paths = [Path(__file__), ROOT / 'experiments/e3/travel_eval.py',
             ROOT / 'benchmarks/ScientificComputation/nodes/tensor_workspace/implementation.py',
             *(ROOT / f'benchmarks/{w}/langgraph_agent/graph.py' for w in plan['composition'])]
    policy = {'capture_index_sha256': digest(args.capture / 'capture-index.json'),
              'source_plan_sha256': digest(args.source / 'plan.json'), 'model_calls': 0,
              'source_sha256': {str(p): digest(p) for p in paths},
              'scientific_limit': 'Original containers were removed and numerical tensors were not archived; replay is separate evidence.'}
    (args.output / 'policy.json').write_text(json.dumps(policy, indent=2) + '\n')
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
                             max_tasks_per_child=1) as pool:
        futures = [pool.submit(score_one, r, args.source, args.output) for r in index['captures']]
        for future in as_completed(futures):
            rows.append(future.result())
            summary = {'expected': 213, 'scored': len(rows), 'statuses': dict(Counter(r['status'] for r in rows)),
                       'by_workload': {w: dict(Counter(r['status'] for r in rows if r['workload'] == w))
                                       for w in plan['composition']}, 'model_calls': 0}
            tmp = args.output / 'summary.tmp'
            tmp.write_text(json.dumps(summary, indent=2) + '\n')
            tmp.replace(args.output / 'summary.json')
            print(json.dumps(summary), flush=True)
    assert len(rows) == 213


if __name__ == '__main__':
    main()
