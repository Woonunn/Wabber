"""Join the matched 203+203 traces and price their native usage consistently."""

import json
import math
import random
import shutil
from collections import Counter
from decimal import Decimal
from pathlib import Path

from experiments.e3 import cloud_replay_aws as aws
from experiments.e3 import cloud_replay_report as ali
from experiments.e3.cloud_replay import ROOT, write
from experiments.e3.cloud_replay_dsh_retail61 import BANK, OUTPUT as RETAIL
from experiments.e3.evidence import usage_index
from experiments.e3.manifest import digest
from experiments.e3.plot_trace_state_vs_llm import load_rows

OUTPUT = ROOT / 'results/e3-deepseek-four-platform-matched406-20261111'
CODEX = ROOT / 'results/e3-codex-cloud-success-20261109'
CODEX_RETAIL = ROOT / 'results/e3-codex-cloud-retail-new-20261109'
MODEL = 'deepseek-v4.1-flash'
PROVIDERS = ('ali_fc', 'ali_agentrun', 'aws_lambda', 'aws_agentcore')


def merge_harness() -> list[dict]:
    """Append the 61 new requests without replacing a retained execution."""
    new = json.loads((RETAIL / 'formal/priced-four-platform.json').read_text())['records']
    old = json.loads((BANK / 'formal/priced-four-platform.json').read_text())['records']
    assert len(new) == 244 and all(r['success'] and not r['skip_waits'] and not r['cost']['missing'] for r in new)
    assert len({r['task'] for r in new}) == 61
    assert len(old) in (568, 812)
    original = [r for r in old if r['workload'] != 'Retail']
    assert len(original) == 568
    merged = aws.merge_records(old, new)
    assert len(merged) == 812
    archive = RETAIL / 'prior-bank-fs-sci'
    if not archive.exists():
        assert len(old) == 568
        for name in ('formal/priced.json', 'formal/priced-aws.json', 'formal/priced-four-platform.json',
                     'deployments.json', 'aws-regular/deployments.json', 'collection-seal.json', 'README.md'):
            target = archive / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(BANK / name, target)
    for r in new:
        directory = Path('formal') / r['key'] / r['provider']
        target = BANK / directory
        if not target.exists():
            shutil.copytree(RETAIL / directory, target)
        assert digest(target / 'result.json') == digest(RETAIL / directory / 'result.json')
        trace = json.loads((target / 'trace.json').read_text())
        assert trace['request_id'] == r['uid'] and trace['business_passed'] == r['business_passed']
        assert trace['replay_success'] and trace['model_calls'] == 0
        assert len(r['invocation_spans']) == r['tool_calls'] + 2
        assert all(s['end_ns'] >= s['start_ns'] for s in trace['spans'])
        assert math.isclose(sum(s['metadata']['requested_ms'] for s in r['wait_spans']) / 1000, r['replay_wait_sum_s'], abs_tol=1e-6)
    for path in (RETAIL / 'formal/native').glob('*.json'):
        if path.name != 'collection.json':
            shutil.copy2(path, BANK / 'formal/native' / path.name)
    collection_path = BANK / 'formal/native/collection.json'
    collection = json.loads(collection_path.read_text())
    collection.update(json.loads((RETAIL / 'formal/native/collection.json').read_text()))
    write(collection_path, collection)
    for target, source in ((BANK / 'deployments.json', RETAIL / 'deployments.json'),
                           (BANK / 'aws-regular/deployments.json', RETAIL / 'aws/deployments.json')):
        data = json.loads(target.read_text())
        data.update(json.loads(source.read_text()))
        write(target, data)
    write(BANK / 'formal/priced.json', {'records': [r for r in merged if r['provider'].startswith('ali_')]})
    write(BANK / 'formal/priced-aws.json', {'records': [r for r in merged if r['provider'].startswith('aws_')]})
    write(BANK / 'formal/priced-four-platform.json', {'records': merged})
    return merged


def main() -> None:
    """Audit measured identities, reprice raw native usage, and seal the 406 bank."""
    OUTPUT.mkdir(exist_ok=False)
    for name, checksum in json.loads((RETAIL / 'run-source-seal.json').read_text())['files'].items():
        assert digest(RETAIL / 'producer-source' / name) == checksum
    selection = json.loads((RETAIL / 'selection.json').read_text())
    for name, checksum in selection['source_sha256'].items():
        assert digest(Path(name)) == checksum, name
    ds_records = merge_harness()
    codex_rows, excluded, codex_evidence = load_rows(ROOT / 'traces/catalog.json', 'codex', MODEL, 'combined-203-v1')
    assert len(codex_rows) == 203 and not excluded
    ds_rows, excluded, ds_evidence = load_rows(ROOT / 'traces/catalog.json', 'deepseek-harness', MODEL,
        include_business_failures=True)
    assert len(ds_rows) == 203 and not excluded and sum(r['business_passed'] for r in ds_rows) == 201
    assert {r['task'] for r in codex_rows} == {r['task'] for r in ds_rows}
    write(BANK / 'selection-complete203.json', {'rows': [{**r, 'key': MODEL + '--' + r['task']} for r in ds_rows],
        'harness': 'deepseek-harness', 'model': MODEL, 'counts': dict(Counter(r['workload'] for r in ds_rows)),
        'source_sha256': ds_evidence, 'original_business_passed': 201, 'original_business_failed': 2,
        'policy': 'Matched official 203; all complete original traces included without changing business verdicts.'})
    codex_records = []
    for folder in (CODEX, CODEX_RETAIL):
        source = folder / 'formal/priced-four-platform.json'
        codex_records.extend(r for r in json.loads(source.read_text())['records'] if r['model'] == MODEL)
        target = OUTPUT / 'prior-pricing' / folder.name / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    assert len(codex_records) == 812
    original = [*codex_records, *ds_records]
    write(OUTPUT / 'original-priced-four-platform.json', {'records': original})
    lower = json.loads((CODEX / 'aws-deepseek-3008-20261110/deployments.json').read_text())
    higher = json.loads((CODEX / 'aws-deepseek-remaining-20261110/deployments.json').read_text())
    codex_high = {r['task'] for r in json.loads((CODEX / 'aws-deepseek-remaining-20261110/selection.json').read_text())['rows']}
    dsh_lower = json.loads((BANK / 'aws-regular/deployments.json').read_text())
    dsh_higher = json.loads((BANK / 'aws-high-memory/deployments.json').read_text())
    dsh_high = {r['task'] for r in json.loads((BANK / 'aws-high-memory/selection.json').read_text())['rows']}
    aliases = {CODEX: json.loads((CODEX / 'deployments.json').read_text()),
               CODEX_RETAIL: json.loads((CODEX_RETAIL / 'deployments.json').read_text()),
               BANK: json.loads((BANK / 'deployments.json').read_text())}
    fx = json.loads((ROOT / 'results/e3-two-arm/initial-final/config.json').read_text())['routing']['fx']
    indexes, records, sources = {}, [], {**codex_evidence, **ds_evidence}
    indexed_source = {(r['harness'], r['task']): r for r in (*codex_rows, *ds_rows)}
    for r in original:
        is_dsh = r['harness'] == 'deepseek-harness'
        folder = BANK if is_dsh else CODEX_RETAIL if r['workload'] == 'Retail' else CODEX
        provider = r['provider']
        if provider.startswith('ali_'):
            d = aliases[folder][r['workload'] + ':' + provider]
        else:
            group = (dsh_higher if r['task'] in dsh_high else dsh_lower) if is_dsh else (higher if r['task'] in codex_high else lower)
            d = group[r['workload'] + ':' + provider]
        native = folder / 'formal/native' / (d['name'] + '.json')
        key = str(native), provider
        if key not in indexes:
            indexes[key] = ali._native_index(json.loads(native.read_text())['events']) if provider.startswith('ali_') else usage_index(native, provider)
            sources[str(native)] = digest(native)
        cost = ali.price(r, d, indexes[key]) if provider.startswith('ali_') else aws.price_aws(r, d, indexes[key], fx)
        assert not cost['missing'] and cost['total_cny'] is not None, (r['harness'], r['task'], provider, cost['missing'])
        source = indexed_source[r['harness'], r['task']]
        assert r['success'] and not r['skip_waits'] and r['tool_calls'] == source['tool_calls']
        assert math.isclose(r['D_llm_s'], source['D_llm_s'], abs_tol=1e-8)
        assert (r['S_read_bytes'], r['S_write_bytes']) == (source['S_read_bytes'], source['S_write_bytes'])
        if provider in ('ali_fc', 'aws_lambda'):
            assert r['state_cleanup']['snapshot_deleted']
        else:
            assert any(x['provider_session_id'] == r['session']['provider_session_id'] and 200 <= x['http_status'] < 300 for x in r['release_receipts'])
        assert math.isclose(cost['total_cny'], sum(l['amount'] for l in cost['lines']), abs_tol=1e-12)
        records.append({**r, 'arrival_id': r['harness'] + '--' + r['task'], 'business_passed': source['business_passed'],
            'cost': cost, 'pricing_basis': 'Same current central tariff and archived FX applied to original attributable native usage.',
            'native_evidence': str(native), 'deployment': d})
    assert len(records) == len({(r['arrival_id'], r['provider']) for r in records}) == 1624
    requests = [{**r, 'arrival_id': r['harness'] + '--' + r['task']} for r in (*codex_rows, *ds_rows)]
    assert len(requests) == len({r['arrival_id'] for r in requests}) == 406
    assert Counter(r['arrival_id'] for r in records) == dict.fromkeys((r['arrival_id'] for r in requests), 4)
    slots_path = ROOT / 'results/e3-four-platform-routing-406-20261110/plan.json'
    slots = json.loads(slots_path.read_text())
    requests.sort(key=lambda r: r['arrival_id'])
    random.Random(9).shuffle(requests)
    requests = [{**r, 'relative_arrival_ms': s['relative_arrival_ms']} for r, s in zip(requests, slots['requests'])]
    assert len(requests) == 406
    sources[str(slots_path)] = digest(slots_path)
    write(OUTPUT / 'requests406.json', {'model': MODEL, 'requests': requests,
        'global_shuffle': True, 'arrival_seed': 9, 'duration_ms': slots['duration_ms'],
        'harnesses': {'codex': 203, 'deepseek-harness': 203}, 'business_failed_requests': [r['arrival_id'] for r in requests if not r['business_passed']]})
    write(OUTPUT / 'priced-four-platform.json', {'records': records})
    summary = {'model': MODEL, 'requests': 406, 'harnesses': {'codex': 203, 'deepseek-harness': 203},
        'measured_records': 1624, 'providers_per_request': 4, 'matched_task_definitions': True,
        'dsh_original_business_passed': 201, 'dsh_original_business_failed': 2,
        'new_retail_executions': 244, 'new_retail_real_cloud_traces': 244,
        'task_model_calls': 0, 'routing_replay_requests': 0,
        'providers': {p: {'executions': len(g := [r for r in records if r['provider'] == p]),
            'total_cny': str(sum((Decimal(str(r['cost']['total_cny'])) for r in g), Decimal(0)))} for p in PROVIDERS},
        'limits': ['Costs are consistently repriced from native usage; original price snapshots are preserved.',
            'The two original DSH Retail business failures remain failures. Cloud success means faithful replay.',
            'Native tariff estimate, not invoice. Preflight/model APIs/network/logs/registry/shared idle and minimum charges excluded.',
            'No cloud rerun of existing Filesystem/Scientific or Codex measurements.']}
    write(OUTPUT / 'summary.json', summary)
    for p in [Path(__file__), ROOT / 'experiments/e3/cloud_replay_report.py', ROOT / 'experiments/e3/cloud_replay_aws.py',
        *list((ROOT / 'atsuite/analysis').glob('*.py')), ROOT / 'experiments/exp1/configs/stage6-tariffs.json']:
        sources[str(p)] = digest(p)
        target = OUTPUT / 'producer-source' / p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    write(OUTPUT / 'source-seal.json', sources)
    write(BANK / 'summary-complete203.json', {'harness': 'deepseek-harness', 'tasks': 203, 'records': 812,
        'original_business_passed': 201, 'original_business_failed': 2, 'all_replays_match': True,
        'comparison_bank': str(OUTPUT), 'consistent_pricing': str(OUTPUT / 'priced-four-platform.json')})
    (BANK / 'README.md').write_text('# Matched DeepSeek Harness cloud measurements\n\nAll 203 requests have four successful faithful cloud replays (812 records): Filesystem 71, official Retail 61, ScientificComputation 71. The two original Retail business failures remain labeled as failures. Legacy easy Retail data is retired and absent.\n\nUse `summary-complete203.json` and the linked 406-request comparison bank for consistently repriced costs; original archived price snapshots retain their original basis. `formal/` holds request receipts, native usage and new Retail cloud traces.\n')
    print(json.dumps({'requests': 406, 'measured_records': 1624, 'new_retail_cloud_traces': 244, 'output': str(OUTPUT)}))


if __name__ == '__main__':
    main()
