"""Native request time excludes warmup and is never substituted with turn duration."""
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from experiments.e3.codex_api_timing import TimingCollector, combine_rounds, summarize


def span(name, identity, start, end, parent=None, **attrs):
    return {'name': name, 'traceId': 'trace', 'spanId': identity, 'parentSpanId': parent,
            'startTimeUnixNano': str(int(start*1e9)), 'endTimeUnixNano': str(int(end*1e9)), 'attributes': attrs}


class TimingTests(unittest.TestCase):
    def test_warmup_and_parallel_calls_and_duplicate_exports(self):
        spans = [span('parent','p',0,20,**{'websocket.warmup':False,'model':'luna'}),
                 span('parent','warm',0,1,**{'websocket.warmup':True}),
                 span('responses_websocket.stream_request','w',.1,1,'warm'),
                 span('responses_websocket.stream_request','a',1,4,'p'),
                 span('responses_websocket.stream_request','b',2,5,'p')]
        calls, summary = summarize(spans+[spans[-1]], 2, True)
        self.assertEqual(len(calls),3)
        self.assertTrue(summary['complete'])
        self.assertEqual(summary['llm_api_total_s'],6)
        self.assertEqual(summary['llm_api_wall_s'],4)
        self.assertIsNone(summarize(spans,3,True)[1]['llm_api_total_s'])
        self.assertFalse(summarize(spans,2,False)[1]['complete'])
        self.assertFalse(summarize(spans+[span('responses.stream_request','http',6,7)],2,True)[1]['complete'])
        self.assertFalse(summarize([spans[-1]],1,True)[1]['complete'])

    def test_local_collector_redacts_and_filters_resume_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            collector=TimingCollector(output)
            raw={'name':'responses_websocket.stream_request','traceId':'t','spanId':'a',
                 'startTimeUnixNano':'1000000000','endTimeUnixNano':'3000000000',
                 'attributes':[{'key':'websocket.warmup','value':{'boolValue':False}},
                               {'key':'user.email','value':{'stringValue':'private@example.com'}}]}
            body={'resourceSpans':[{'scopeSpans':[{'spans':[raw]}]}]}
            request=urllib.request.Request(f'http://127.0.0.1:{collector.server.server_port}/v1/traces',
                                           data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(request) as response:self.assertEqual(response.status,200)
            events=[{'type':'token_usage_record','payload':{'turn_id':'old','response_id':'old-response'}},
                    {'type':'turn_context','payload':{'turn_id':'new'}},
                    {'type':'token_usage_record','payload':{'turn_id':'new','response_id':'new-response'}}]
            (output/'rollout.jsonl').write_text('\n'.join(map(json.dumps,events)))
            summary=collector.finish(True)
            self.assertEqual(summary['llm_api_total_s'],2)
            self.assertNotIn('private@example.com',(output/'otel-spans.jsonl').read_text())
            combined=output/'combined';combined.mkdir()
            self.assertEqual(combine_rounds([output],combined)['llm_api_total_s'],2)
            absent=output/'missing';absent.mkdir()
            self.assertIsNone(combine_rounds([output,absent],combined)['llm_api_total_s'])
