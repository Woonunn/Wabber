"""Measure all 61 native DSH official Retail traces on four cloud providers."""

import argparse
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
from dotenv import load_dotenv

from experiments.e3 import cloud_replay_aws as aws
from experiments.e3 import cloud_replay_harness as harness
from experiments.e3 import cloud_replay_retail as ali
from experiments.e3.capture_deepseek_retail61 import OUTPUT as CAPTURE
from experiments.e3.cloud_replay import ROOT, measure, write
from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import load_rows

OUTPUT = ROOT / 'results/e3-deepseek-harness-retail-official61-cloud-20261111'
BANK = ROOT / 'results/e3-deepseek-harness-cloud-20261111'
CODEX_RETAIL = ROOT / 'results/e3-codex-cloud-retail-new-20261109'
PROVIDERS = (*harness.ALI, *harness.AWS)
PREFIX = 'e3dsh-retail61-20261111'


def prepare() -> dict:
    """Seal complete captures, retaining the two original business failures."""
    if (OUTPUT / 'selection.json').exists():
        return json.loads((OUTPUT / 'selection.json').read_text())
    rows, excluded, evidence = load_rows(ROOT / 'traces/catalog.json', harness.HARNESS, harness.MODEL,
        'retail-official61-v1', include_business_failures=True)
    assert len(rows) == 61 and not excluded and sum(r['business_passed'] for r in rows) == 59
    baseline = json.loads((ROOT / 'traces/datasets/combined-203-v1/plan.json').read_text())
    assert {r['task'] for r in rows} == {t['id'] for t in baseline['tasks'] if t['workload'] == 'Retail'}
    context = OUTPUT / 'image'
    (context / 'replay').mkdir(parents=True)
    specs = {}
    for row in rows:
        row['key'] = harness.MODEL + '--' + row['task']
        row['replay_validation_basis'] = 'Exact frozen tool outputs and captured final DB, independent of original business verdict.'
        spec = json.loads((Path(row['directory']) / 'replay.json').read_text())
        assert spec['original_business_passed'] == row['business_passed']
        specs[row['key']] = spec
    database = CAPTURE / 'captures/shared/retail-db.json'
    shutil.copy2(database, context / 'replay/retail-db.json')
    evidence[str(database)] = digest(database)
    write(context / 'replay/tasks.json', specs)
    shutil.copy2(ROOT / 'experiments/e3/cloud_replay_tools.py', context / 'cloud_replay_tools.py')
    bases = {'ali': 'e3-codex-retail:20261109', 'aws_lambda': 'e3codex-aws-20261110-aws_lambda:latest',
             'aws_agentcore': 'e3codex-aws-20261110-aws_agentcore-retail:latest'}
    image_ids = {}
    for provider, base in bases.items():
        image_ids[provider] = subprocess.check_output(['docker', 'image', 'inspect', base, '--format', '{{.Id}}'], text=True).strip()
        (context / ('Dockerfile.' + provider)).write_text(f'FROM {base}\nCOPY replay /app/replay\nCOPY cloud_replay_tools.py /app/cloud_replay_tools.py\n')
    selection = {'rows': rows, 'harness': harness.HARNESS, 'model': harness.MODEL, 'dataset': 'retail-official61-v1',
        'source_sha256': evidence, 'base_images': image_ids, 'original_business_passed': 59,
        'original_business_failed': 2, 'cloud_replays_planned': 244, 'model_calls': 0,
        'account_id': boto3.client('sts').get_caller_identity()['Account'], 'image_tag_prefix': PREFIX,
        'deployment_name_prefix': 'e3dshofficial61', 'deployment_date': '20261111',
        'policy': 'Replay all 61 complete original traces; preserve business failures; no model or customer API calls.'}
    write(OUTPUT / 'selection.json', selection)
    write(OUTPUT / 'selection-seal.json', {'selection_sha256': digest(OUTPUT / 'selection.json'),
        'files': {str(p.relative_to(context)): digest(p) for p in context.rglob('*') if p.is_file()}})
    return selection


def build() -> None:
    """Overlay only the sealed task payload on the proven provider runtimes."""
    for provider in ('ali', *harness.AWS):
        subprocess.run(['docker', 'build', '--platform', 'linux/arm64' if provider == 'aws_agentcore' else 'linux/amd64',
            '-f', str(OUTPUT / 'image' / ('Dockerfile.' + provider)), '-t', PREFIX + '-' + provider, str(OUTPUT / 'image')], check=True)


def aws_context() -> None:
    """Keep this new cohort isolated from all existing measured executions."""
    aws.OUTPUT = OUTPUT / 'aws'
    aws.PREVIOUS = aws.RETAIL = OUTPUT


def deploy() -> None:
    """Clone the current official Retail Ali functions and make fresh AWS targets."""
    ali.PREVIOUS = CODEX_RETAIL
    ali.deploy(output=OUTPUT, image_tag=PREFIX + '-ali', workload='Retail', prefix='e3dshofficial61-20261111')
    aws_context()
    aws.OUTPUT.mkdir(exist_ok=True)
    shutil.copy2(OUTPUT / 'selection.json', aws.OUTPUT / 'selection.json')
    aws.deploy(3008)


def deployments() -> dict:
    """Check the account and resource settings before every execution phase."""
    aws_targets = json.loads((OUTPUT / 'aws/deployments.json').read_text())
    account = boto3.client('sts').get_caller_identity()['Account']
    assert all(d['account_id'] == account for d in aws_targets.values())
    selection = json.loads((OUTPUT / 'selection.json').read_text())
    assert account == selection['account_id'] == os.environ['AWS_ACCOUNT_ID']
    actual = boto3.client('lambda').get_function_configuration(FunctionName=aws_targets['Retail:aws_lambda']['name'])
    assert actual['MemorySize'] == 3008 and actual['State'] == 'Active'
    return {**json.loads((OUTPUT / 'deployments.json').read_text()), **aws_targets}


def run(phase: str) -> dict:
    """Resume terminal receipts without repeating any request or changing verdicts."""
    selection = json.loads((OUTPUT / 'selection.json').read_text())
    seal = json.loads((OUTPUT / 'selection-seal.json').read_text())
    assert digest(OUTPUT / 'selection.json') == seal['selection_sha256']
    for name, checksum in selection['source_sha256'].items():
        assert digest(Path(name)) == checksum, name
    for name, checksum in seal['files'].items():
        assert digest(OUTPUT / 'image' / name) == checksum, name
    rows = selection['rows']
    if phase == 'preflight':
        chosen = {max(rows, key=lambda r: r['tool_calls'])['task'], max(rows, key=lambda r: r['S_total_MiB'])['task']}
        readonly = [r for r in rows if r['S_write_bytes'] == 0]
        if readonly:
            chosen.add(max(readonly, key=lambda r: r['tool_calls'])['task'])
        chosen.update(r['task'] for r in rows if not r['business_passed'])
        rows = [r for r in rows if r['task'] in chosen]
    else:
        assert json.loads((OUTPUT / 'preflight-summary.json').read_text())['all_successful']
    targets = deployments()
    destination = OUTPUT / phase
    destination.mkdir(exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=16 if phase == 'preflight' else 32) as pool:
        jobs = []
        for row in rows:
            for provider in PROVIDERS:
                path = destination / row['key'] / provider / 'result.json'
                if path.exists():
                    results.append(json.loads(path.read_text()))
                else:
                    jobs.append(pool.submit(measure, row, provider, targets['Retail:' + provider], destination,
                        skip_waits=phase == 'preflight'))
        for job in as_completed(jobs):
            result = job.result()
            results.append(result)
            print(json.dumps({k: result.get(k) for k in ('task', 'provider', 'success', 'business_passed', 'error')}), flush=True)
            write(OUTPUT / (phase + '-status.json'), {'planned': len(rows) * 4, 'completed': len(results),
                'passed': sum(r['success'] for r in results)})
    summary = {'planned': len(rows) * 4, 'completed': len(results), 'passed': sum(r['success'] for r in results),
        'all_successful': len(results) == len(rows) * 4 and all(r['success'] for r in results)}
    write(OUTPUT / (phase + '-summary.json'), summary)
    return summary


def collect() -> dict:
    """Retain attributable native usage and exactly the existing CNY/USD schema."""
    deployments()
    harness.OUTPUT = OUTPUT
    ali_summary = harness.collect_ali('formal')
    aws_context()
    aws_summary = aws.collect('formal')
    summary = {'ali_executions': ali_summary['records'], 'ali_priced': ali_summary['priced'],
        'aws_executions': aws_summary['executions'], 'aws_priced': aws_summary['priced_executions'],
        'aws_missing': aws_summary['missing']}
    write(OUTPUT / 'pricing-summary.json', summary)
    return summary


def main() -> None:
    """Run explicit resumable phases; task models are never invoked."""
    load_dotenv(ROOT / '.env')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'build', 'deploy', 'preflight', 'formal', 'collect', 'all'])
    args = parser.parse_args()
    if args.action == 'prepare':
        print(json.dumps({'tasks': len(prepare()['rows'])}), flush=True)
    elif args.action == 'build':
        build()
    elif args.action == 'deploy':
        deploy()
    elif args.action in {'preflight', 'formal'}:
        print(json.dumps(run(args.action)), flush=True)
    elif args.action == 'collect':
        print(json.dumps(collect()), flush=True)
    else:
        prepare()
        build()
        deploy()
        for phase in ('preflight', 'formal'):
            print(json.dumps({'stage': phase}), flush=True)
            assert run(phase)['all_successful']
        while True:
            result = collect()
            print(json.dumps({'stage': 'pricing', **result}), flush=True)
            if result['ali_priced'] == result['aws_priced'] == 122:
                break
            time.sleep(45)
        print(json.dumps({'stage': 'collection-complete', 'executions': 244}), flush=True)


if __name__ == '__main__':
    main()
