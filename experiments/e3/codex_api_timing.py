"""Collect native Codex OTLP spans locally; never infer API time from tool gaps."""

import json
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ATTRIBUTES = {'model', 'transport', 'api.path', 'http.method', 'websocket.warmup',
              'turn_id', 'turn.id', 'conversation.id', 'code.file.path', 'code.line.number'}


def union_seconds(intervals: list[tuple[int, int]]) -> float:
    """Measure occupied wall time without double-counting parallel requests."""
    total, end = 0, 0
    for start, finish in sorted(intervals):
        total += max(0, finish - max(start, end))
        end = max(end, finish)
    return total / 1e9


def summarize(spans: list[dict], expected_responses: int | None, clean_exit: bool) -> tuple[list[dict], dict]:
    """Count WS request lifetimes once; fail closed for unsupported HTTP stream spans."""
    by_id = {(s['traceId'], s['spanId']): s for s in spans}
    calls, unsupported = [], []
    for span in by_id.values():
        name = span['name']
        if name in {'responses.stream_request', 'responses.stream'}:
            # These HTTP spans can end at response headers, before the SSE body finishes.
            unsupported.append(span['spanId'])
        if name != 'responses_websocket.stream_request':
            continue
        attrs, current, seen = {}, span, set()
        while current is not None and current['spanId'] not in seen:
            seen.add(current['spanId'])
            for key, value in current.get('attributes', {}).items():
                attrs.setdefault(key, value)
            current = by_id.get((span['traceId'], current.get('parentSpanId')))
        start, end = int(span['startTimeUnixNano']), int(span['endTimeUnixNano'])
        if end < start or start <= 0:
            raise ValueError('Invalid native API span timestamps')
        warmup = attrs.get('websocket.warmup')
        calls.append({'api_call_id': span['spanId'], 'trace_id': span['traceId'], 'started_ns': start,
                      'ended_ns': end, 'started_utc': datetime.fromtimestamp(start/1e9, UTC).isoformat(),
                      'ended_utc': datetime.fromtimestamp(end/1e9, UTC).isoformat(),
                      'duration_s': (end-start)/1e9, 'transport': 'responses_websocket',
                      'warmup': warmup, 'model': attrs.get('model'),
                      'turn_id': attrs.get('turn_id', attrs.get('turn.id')),
                      'source': 'native_otlp_request_span', 'status': span.get('status', {})})
    calls.sort(key=lambda c: c['started_ns'])
    generation = [c for c in calls if c['warmup'] is False]
    intervals = [(c['started_ns'], c['ended_ns']) for c in generation]
    complete = (clean_exit and expected_responses is not None and expected_responses > 0
                and len(generation) == expected_responses and not unsupported
                and all(type(c['warmup']) is bool for c in calls))
    summary = {'complete': complete, 'generation_api_calls': len(generation),
               'recorded_model_responses': expected_responses, 'warmup_calls': sum(c['warmup'] is True for c in calls),
               'unsupported_http_spans': unsupported,
               'observed_api_duration_sum_s': sum(c['duration_s'] for c in generation),
               'llm_api_total_s': sum(c['duration_s'] for c in generation) if complete else None,
               'llm_api_wall_s': union_seconds(intervals) if complete else None,
               'boundary': 'Codex native WebSocket request lifetime through response stream completion; includes client/network latency, not GPU-only time',
               'coverage_note': 'Mismatched response counts, retries, missing spans, abnormal exit or HTTP fallback leave the total unknown; observed spans remain available.'}
    return calls, summary


class TimingCollector:
    """A per-Codex-process loopback OTLP/HTTP JSON receiver; no extra dependency."""
    def __init__(self, output: Path):
        self.output = output
        self.spans = []
        self.errors = []
        self.lock = threading.Lock()
        collector = self
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                try:
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 32 * 1024**2:
                        raise ValueError('Invalid OTLP body size')
                    body = json.loads(self.rfile.read(size))
                    for resource in body.get('resourceSpans', []):
                        for scope in resource.get('scopeSpans', []):
                            for raw in scope.get('spans', []):
                                attrs = {a['key']: next(iter(a['value'].values())) for a in raw.get('attributes', [])
                                         if a['key'] in ATTRIBUTES}
                                span = {k: raw[k] for k in ('name', 'traceId', 'spanId', 'startTimeUnixNano', 'endTimeUnixNano')}
                                span.update(parentSpanId=raw.get('parentSpanId'), status={'code': raw.get('status', {}).get('code', 0)}, attributes=attrs)
                                with collector.lock:
                                    collector.spans.append(span)
                                    with (output / 'otel-spans.jsonl').open('a') as stream:
                                        stream.write(json.dumps(span) + '\n')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(b'{}')
                except Exception as exc:
                    collector.errors.append(str(exc))
                    self.send_error(400)
            def log_message(self, *args):
                pass
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
        self.thread.start()

    def config(self) -> dict[str, str]:
        return {'otel.exporter': '"none"', 'otel.log_user_prompt': 'false',
                'otel.trace_exporter': '{otlp-http={endpoint="http://127.0.0.1:'
                    + str(self.server.server_port) + '/v1/traces",protocol="json"}}'}

    def finish(self, clean_exit: bool) -> dict:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        expected = None
        rollout = self.output / 'rollout.jsonl'
        if rollout.exists():
            rows = [json.loads(line) for line in rollout.read_text().splitlines()]
            contexts = [r['payload'] for r in rows if r['type'] == 'turn_context']
            if contexts:
                turn = contexts[-1]['turn_id']
                expected = len({r['payload']['response_id'] for r in rows if r['type'] == 'token_usage_record'
                                and r['payload'].get('turn_id') == turn})
        calls, summary = summarize(self.spans, expected, clean_exit and not self.errors)
        summary['collector_errors'] = self.errors
        (self.output / 'llm-api-calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
        (self.output / 'llm-api-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        return summary


def combine_rounds(folders: list[Path], output: Path) -> dict:
    """Include every repair round exactly once, retaining unknown coverage."""
    summaries, calls = [], []
    for number, folder in enumerate(folders):
        path = folder / 'llm-api-summary.json'
        summaries.append(json.loads(path.read_text()) if path.exists() else {'complete': False})
        path = folder / 'llm-api-calls.jsonl'
        if path.exists():
            calls.extend({**json.loads(line), 'round': number} for line in path.read_text().splitlines())
    generation = [c for c in calls if c['warmup'] is False]
    complete = bool(summaries) and all(s['complete'] for s in summaries)
    summary = {'complete': complete, 'rounds': summaries, 'generation_api_calls': len(generation),
               'llm_api_total_s': sum(c['duration_s'] for c in generation) if complete else None,
               'llm_api_wall_s': union_seconds([(c['started_ns'], c['ended_ns']) for c in generation]) if complete else None}
    (output / 'llm-api-calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
    (output / 'llm-api-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary
