"""Validate Codex answers while MCP state is alive, then resume with bounded feedback."""

import asyncio
import importlib
import json
import shutil
import time
import uuid
from pathlib import Path

from experiments.e3 import codex_capture

# Official TravelPlanner evaluator processes each load a sizable offline database.
VALIDATION_SLOTS = asyncio.Semaphore(2)


class ValidationTools:
    def __init__(self, endpoint: str, uid: str, output: Path):
        self.endpoint, self.uid, self.output = endpoint, uid, output

    async def call(self, name, args, key):
        from fastmcp import Client
        started = time.time_ns()
        async with Client(self.endpoint + '/mcp', timeout=240) as client:
            response = await client.call_tool(name, {**args, 'uid': self.uid}, raise_on_error=False)
        event = {'kind': 'validation_tool', 'name': name, 'args': args, 'uid': self.uid,
                 'started_ns': started, 'ended_ns': time.time_ns(), 'is_error': response.is_error,
                 'structured_content': response.structured_content, 'meta': response.meta,
                 'content': [c.model_dump(mode='json') for c in response.content]}
        with (self.output / 'validation-tools.jsonl').open('a') as stream:
            stream.write(json.dumps(event) + '\n')
        if response.is_error:
            raise RuntimeError('Validation tool failed: ' + name)
        if response.structured_content is None or 'result' not in response.structured_content:
            raise ValueError('Validation tool did not return its result envelope')
        return response.structured_content['result']


async def validate_answer(task: dict, workload: str, config: dict, uid: str, folder: Path) -> dict:
    """Return unchanged validator output, keeping infrastructure errors distinct."""
    try:
        answer = json.loads((folder / 'answer.txt').read_text())
        if not isinstance(answer, dict):
            raise ValueError('The answer must be a JSON object')
    except (ValueError, OSError) as exc:
        return {'ok': False, 'basis': 'required final JSON answer', 'feedback': str(exc)}
    validator = importlib.import_module(f'benchmarks.{workload}.langgraph_agent.graph').validate
    async with VALIDATION_SLOTS:
        return await validator(task, answer, ValidationTools(config['tool']['endpoint'], uid, folder))


def repair_prompt(validation: dict, uid: str) -> str:
    """Expose validator feedback without supplying hidden fixture answers."""
    return ('The independent benchmark validator rejected your final answer. Fix the task using the benchmark tools '
            'and submit a complete corrected JSON answer. Do not modify the validator or claim success without evidence. '
            f'Keep using uid={uid}; the same MCP runtime and stored state remain available. '
            'For a review, recheck the changed code and required tests; a finding must identify a concrete introduced defect.\n'
            'Validation feedback:\n' + json.dumps(validation, ensure_ascii=False))


def outcome(directory: Path) -> dict:
    """Read the final validation outcome separately from trace completeness."""
    return json.loads((directory / 'result.json').read_text())['outcome']


async def run(task_id: str, config: dict, output: Path, *, manifest: Path, workload: str) -> dict:
    capture = codex_capture
    if config["model"].get("provider") == "omp":
        from experiments.e3 import omp_capture as capture
    max_repairs = config['model'].get('max_repairs', 3)
    if type(max_repairs) is not int or max_repairs < 0:
        raise ValueError('max_repairs must be a nonnegative integer')
    task = next(t for t in json.loads(manifest.read_text())['tasks'] if t['task_id'] == task_id)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'rounds').mkdir()
    uid, thread, feedback = uuid.uuid4().hex, None, None
    rounds = []
    started = time.time_ns()
    for number in range(max_repairs + 1):
        folder = output / 'rounds' / f'{number:02d}'
        execution = await capture.run(task_id, config, folder, manifest=manifest, workload=workload,
                                            resume_id=thread, uid=uid, prompt=feedback)
        if thread and execution['request_id'] != thread:
            raise RuntimeError('Repair unexpectedly started a different agent session')
        thread = execution['request_id']
        row = {'round': number, 'trace': str(folder), 'execution': execution}
        if execution['task_status'] == 'agent_completed':
            try:
                validation_started = time.time_ns()
                row['validation'] = await validate_answer(task, workload, config, uid, folder)
                row['validation_started_ns'] = validation_started
                row['validation_ended_ns'] = time.time_ns()
                if type(row['validation'].get('ok')) is not bool:
                    raise ValueError('Validator must return a boolean ok')
            except Exception as exc:
                row['validation_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        (folder / 'validation.json').write_text(json.dumps(row, indent=2) + '\n')
        rounds.append(row)
        (output / 'rounds.json').write_text(json.dumps(rounds, indent=2) + '\n')
        if 'validation' not in row or 'validation_error' in row or row['validation']['ok']:
            break
        feedback = repair_prompt(row['validation'], uid)
    final = rounds[-1]
    validation = final.get('validation', {'status': 'not_evaluated'})
    success = validation.get('ok') if 'validation_error' not in final else None
    executed = final['execution']['task_status'] == 'agent_completed'
    final_outcome = {**final['execution'], 'trace': str(output.resolve()),
        'capture_status': 'complete' if all(r['execution']['capture_status'] == 'complete' for r in rounds) else 'incomplete',
        'task_status': 'complete' if success is True else 'business_failed' if success is False else 'failed',
        'business_success': success, 'validation': validation, 'rounds': len(rounds), 'repairs': len(rounds) - 1,
        'first_attempt_success': rounds[0].get('validation', {}).get('ok'),
        'failure_origin': None if success is True else 'task' if success is False else 'validation' if executed else config['model'].get('provider', 'codex'),
        'error': final.get('validation_error') or final['execution'].get('error'),
        'usage': {k: sum(r['execution'].get('usage', {}).get(k, 0) or 0 for r in rounds)
                  for k in {k for r in rounds for k in r['execution'].get('usage', {})}},
        'tool_calls': sum(r['execution']['tool_calls'] for r in rounds),
        'successful_tool_calls': sum(r['execution']['successful_tool_calls'] for r in rounds)}
    for name in ('events.jsonl', 'timed-events.jsonl', 'stderr.log'):
        with (output / name).open('wb') as target:
            for row in rounds:
                target.write((Path(row['trace']) / name).read_bytes())
    for name in ('answer.txt', 'rollout.jsonl'):
        path = Path(final['trace']) / name
        if path.exists():
            shutil.copyfile(path, output / name)
    from experiments.e3.codex_api_timing import combine_rounds
    final_outcome['llm_api_timing'] = combine_rounds([Path(r['trace']) for r in rounds], output)
    (output / 'result.json').write_text(json.dumps({'uid': uid, 'model': config['model']['name'],
        'started_ns': started, 'ended_ns': time.time_ns(), 'max_repairs': max_repairs,
        'outcome': final_outcome}, indent=2) + '\n')
    return final_outcome
