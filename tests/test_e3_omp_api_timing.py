"""Use a real local HTTP stream to check duration, retry accounting and redaction."""

import json
import http.client
import tempfile
import threading
import time
import unittest
import socketserver
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from experiments.e3.omp_api_timing import TimingProxy


class TimingTests(unittest.TestCase):
    def test_client_disconnect_still_drains_upstream_through_completion(self):
        class Upstream(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n')
                self.wfile.flush()
                time.sleep(.05)
                self.wfile.write(b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n')
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        original_write = socketserver._SocketWriter.write
        for translate in (False, True):
            with self.subTest(translate=translate), tempfile.TemporaryDirectory() as temporary:
                proxy = TimingProxy(Path(temporary), f'http://127.0.0.1:{server.server_port}/v1',
                                    'fixture', api_path='responses', flat_tool_namespaces=translate)
                def disconnected(writer, data):
                    if writer._sock.getsockname()[1] == proxy.server.server_port and data.startswith(b'data: '):
                        raise BrokenPipeError('client closed')
                    return original_write(writer, data)
                req = urllib.request.Request(proxy.base_url+'/responses',
                    data=b'{"model":"fixture","stream":true}', headers={'Content-Type':'application/json'})
                with patch.object(socketserver._SocketWriter, 'write', disconnected):
                    with urllib.request.urlopen(req) as response:
                        response.read()
                    summary = proxy.finish(True, 1)
                self.assertTrue(summary['complete'])
                self.assertTrue(proxy.calls[0]['downstream_disconnected'])
                self.assertEqual(proxy.calls[0]['termination'], 'stream_eof')
                self.assertGreaterEqual(summary['attempt_duration_sum_s'], .05)

    def test_terminal_rate_limit_keeps_attempt_timing_and_retry_after(self):
        class Upstream(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(429)
                self.send_header('Retry-After', '30')
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"rate limited"}}')
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as temporary:
            proxy = TimingProxy(Path(temporary), f'http://127.0.0.1:{server.server_port}/v1', 'fixture',
                                api_path='responses',flat_tool_namespaces=True)
            req = urllib.request.Request(proxy.base_url+'/responses',
                data=b'{"model":"fixture","stream":true}',headers={'Content-Type':'application/json'})
            with self.assertRaises(urllib.error.HTTPError) as failed:
                urllib.request.urlopen(req)
            failed.exception.read()
            failed.exception.close()
            summary = proxy.finish(False, 0)
            self.assertFalse(summary['complete'])
            self.assertTrue(summary['attempt_timing_complete'])
            self.assertEqual(proxy.calls[0]['http_status'],429)
            self.assertEqual(proxy.calls[0]['retry_after'],'30')
            self.assertEqual(len(proxy.calls),1)

    def test_namespace_sse_translation_preserves_optional_space_frames_arguments_and_history(self):
        received = []
        arguments = '{"message":"private-answer"}'
        class Upstream(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                item = {'type':'function_call','id':'item','call_id':'call',
                        'name':'mcp__benchmark__speak','arguments':arguments}
                events = [{'type':'response.output_item.added','item':item},
                          {'type':'response.output_item.done','item':item},
                          {'type':'response.completed','response':{'id':'resp','status':'completed','output':[item]}}]
                body = b': keepalive\r\n\r\n' + b''.join(
                    b'event: ' + e['type'].encode() + b'\r\ndata:' + (b' ' if i == 0 else b'')
                    + json.dumps(e).encode() + b'\r\n\r\n' for i, e in enumerate(events))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                for offset in range(0, len(body), 7):
                    self.wfile.write(body[offset:offset+7])
                    self.wfile.flush()
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proxy = TimingProxy(root, f'http://127.0.0.1:{server.server_port}/v1', 'fixture',
                                api_path='responses', flat_tool_namespaces=True)
            request = {'model':'fixture','stream':True,'tools':[{'type':'namespace','name':'mcp__benchmark',
                'tools':[{'type':'function','name':'speak','parameters':{'type':'object'}}]}],
                'input':[{'type':'function_call','name':'speak','namespace':'mcp__benchmark',
                          'call_id':'old_call','arguments':arguments},
                         {'type':'function_call_output','call_id':'old_call','output':'private-output'}]}
            req = urllib.request.Request(proxy.base_url+'/responses', data=json.dumps(request).encode(),
                                         headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req) as response:
                body = response.read().decode()
            summary = proxy.finish(True, 1)
            self.assertTrue(summary['complete'])
            self.assertEqual(received[0]['tools'][0]['name'], 'mcp__benchmark__speak')
            self.assertEqual(received[0]['input'][0]['name'], 'mcp__benchmark__speak')
            self.assertNotIn('namespace', received[0]['input'][0])
            self.assertEqual(received[0]['input'][1]['output'], 'private-output')
            frames = body.replace('\r\n','\n').split('\n\n')
            events = [json.loads(line[6:]) for frame in frames for line in frame.splitlines() if line.startswith('data: ')]
            self.assertEqual(len(events), 3)
            for event in events:
                item = event.get('item') or event['response']['output'][0]
                self.assertEqual((item['namespace'], item['name']), ('mcp__benchmark','speak'))
                self.assertEqual(item['arguments'], arguments)
                self.assertEqual(item['call_id'], 'call')
            for path in root.iterdir():
                self.assertNotIn('private-', path.read_text())

    def test_responses_route_completion_and_retry_rounds(self):
        received = []
        class Upstream(BaseHTTPRequestHandler):
            def do_POST(self):
                self.assert_headers = self.headers.get_all('Content-Length')
                if len(self.assert_headers) != 1:
                    self.send_error(400, 'Duplicate Content-Length')
                    return
                received.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'data: {"type":"response.output_text.delta","delta":"private-answer"}\n\n')
                self.wfile.flush()
                time.sleep(.05)
                self.wfile.write(b'data: {"type":"response.completed","response":{"id":"resp_1","model":"test-model","usage":{"input_tokens":5}}}\n\n')
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proxy = TimingProxy(root, f'http://127.0.0.1:{server.server_port}/v1', 'test-model',
                                api_path='responses', request_overrides={'provider':{'only':['groq'],'allow_fallbacks':False}})
            for content in ('private-prompt', 'private-prompt', 'next-prompt'):
                body = json.dumps({'model':'test-model','stream':True,'input':content}).encode()
                from urllib.parse import urlsplit
                address = urlsplit(proxy.base_url)
                client = http.client.HTTPConnection(address.hostname, address.port)
                client.request('POST','/v1/responses',body,headers={'content-length':str(len(body)),
                    'Content-Type':'application/json','Authorization':'Bearer private-secret'})
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                response.read()
                client.close()
            summary = proxy.finish(True, 3)
            self.assertTrue(summary['complete'])
            self.assertGreaterEqual(summary['attempt_duration_sum_s'], .15)
            self.assertEqual([(c['round'],c['attempt']) for c in proxy.calls], [(1,1),(1,2),(2,1)])
            self.assertEqual(received[0][0], '/v1/responses')
            self.assertEqual(received[0][1]['provider']['only'], ['groq'])
            self.assertEqual(proxy.calls[0]['response_metadata']['id'], 'resp_1')
            for path in root.iterdir():
                self.assertNotIn('private-', path.read_text())

    def test_nonstreaming_duration_includes_entire_response(self):
        class Upstream(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"answer":')
                self.wfile.flush()
                time.sleep(.12)
                self.wfile.write(b'56}')

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as directory:
            proxy = TimingProxy(Path(directory), f'http://127.0.0.1:{server.server_port}/v1',
                                'test-model', require_stream=False)
            request = urllib.request.Request(proxy.base_url + '/chat/completions',
                data=json.dumps({'model': 'test-model'}).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request) as response:
                self.assertEqual(json.load(response), {'answer': 56})
            summary = proxy.finish(True, 1)
            self.assertTrue(summary['complete'])
            self.assertGreaterEqual(summary['llm_api_total_s'], .12)

    def test_stream_end_retry_and_no_secret_in_evidence(self):
        class Upstream(BaseHTTPRequestHandler):
            attempts = 0

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                Upstream.attempts += 1
                self.send_response(503 if Upstream.attempts == 1 else 200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"content":"private-answer"}\n\n')
                self.wfile.flush()
                time.sleep(.12)
                if Upstream.attempts != 3:
                    self.wfile.write(b'data: [DONE]\n\n')

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            proxy = TimingProxy(output, f"http://127.0.0.1:{server.server_port}/v1", "test-model")
            for _ in range(2):
                request = urllib.request.Request(proxy.base_url + "/chat/completions",
                    data=json.dumps({"model": "test-model", "stream": True, "messages": "private-prompt"}).encode(),
                    headers={"Authorization": "Bearer private-secret", "Content-Type": "application/json"})
                try:
                    response = urllib.request.urlopen(request)
                except urllib.error.HTTPError as exc:
                    response = exc
                with response:
                    response.read()
            summary = proxy.finish(True, 1)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["generation_api_calls"], 2)
            self.assertGreaterEqual(summary["llm_api_total_s"], .24)
            events = [json.loads(line) for line in (output / "llm-api-events.jsonl").read_text().splitlines()]
            self.assertEqual([e["event"] for e in events], ["start", "end", "start", "end"])
            for path in output.iterdir():
                self.assertNotIn("private-", path.read_text())
            incomplete = output / 'incomplete'
            incomplete.mkdir()
            proxy = TimingProxy(incomplete, f"http://127.0.0.1:{server.server_port}/v1", "test-model")
            request.full_url = proxy.base_url + '/chat/completions'
            with urllib.request.urlopen(request) as response:
                response.read()
            summary = proxy.finish(True, 1)
            self.assertFalse(summary['complete'])
            self.assertTrue(summary['attempt_timing_complete'])
            self.assertEqual(summary['incomplete_response_streams'], 1)
            self.assertGreaterEqual(summary['attempt_duration_sum_s'], .12)

    def test_missing_http_calls_cannot_claim_timing_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            proxy = TimingProxy(Path(directory), "http://127.0.0.1:1/v1", "test-model")
            self.assertFalse(proxy.finish(True, 1)["complete"])
