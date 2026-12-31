import json, os, socket, subprocess, sys, tempfile, threading, time, unittest, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler
from agentreplay import trace
from agentreplay.adapters import sse
from agentreplay.proxy import LocalServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAT = {"model": "gpt-4o-mini", "stream": True, "messages": [{"role": "user", "content": "go"}]}

def stream(*chunks, done=True):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n" if done else "")
    return body.encode()

def delta(finish=None, **d):
    return {"choices": [{"index": 0, "delta": d, "finish_reason": finish}]}

def part(i, args, name=None, call_id=None):
    return {"index": i, "id": call_id, "function": {"name": name, "arguments": args}}

SECRET = "sk-" + "abcd1234" * 3
TWO_CALLS = stream(delta(content="key " + SECRET[:9]), delta(content=SECRET[9:]),
                   delta(tool_calls=[part(0, '{"ci', "weather", "a"), part(1, '{"city":', "weather", "b")]),
                   delta(tool_calls=[part(1, ' "Oslo"}')]), delta(tool_calls=[part(0, 'ty": "Lima"}')]),
                   delta("tool_calls"), {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}})

class Day11(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p = lambda n: os.path.join(d.name, n)

    def cli(self, *args):
        return subprocess.run([sys.executable, "-m", "agentreplay", *args], cwd=ROOT,
                              capture_output=True, text=True, timeout=60)

    def record(self, body, *extra):
        """One proxied call against a fake upstream. -> (exit code, client status, client bytes, path)"""
        class Fake(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(handler):
                handler.rfile.read(int(handler.headers["Content-Length"]))
                handler.send_response(200)
                handler.send_header("Content-Type", "text/event-stream")
                handler.end_headers()
                for i in range(0, len(body), 7):  # arbitrary chunk boundaries
                    handler.wfile.write(body[i:i + 7])
                    handler.wfile.flush()

        fake = LocalServer(("127.0.0.1", 0), Fake)
        self.addCleanup(fake.server_close)
        self.addCleanup(fake.shutdown)
        threading.Thread(target=fake.serve_forever, daemon=True).start()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = self.p("t.jsonl")
        proxy = subprocess.Popen([sys.executable, "-m", "agentreplay", "record", "--proxy", "--upstream",
                                  f"http://127.0.0.1:{fake.server_port}", "--port", str(port), "--max-calls", "1",
                                  "-o", out, *extra], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(proxy.wait)  # cleanups run last-first: kill, then reap
        self.addCleanup(proxy.kill)
        deadline = time.monotonic() + 30
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                self.assertLess(time.monotonic(), deadline, "proxy did not start")
                time.sleep(0.1)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(CHAT).encode())
        try:
            with opener.open(req, timeout=30) as r:
                status, seen = r.status, r.read()
        except urllib.error.HTTPError as e:
            status, seen = e.code, e.read()
        if status == 400:  # rejected requests don't count toward --max-calls
            return None, status, seen, out
        return proxy.wait(timeout=30), status, seen, out

    def test_stream_is_relayed_reassembled_redacted_and_replayable(self):
        code, _, seen, out = self.record(TWO_CALLS)
        self.assertEqual((code, seen), (0, TWO_CALLS))  # the client gets the bytes unchanged
        steps = trace.load(out)[1]
        value = steps[0]["response"]["value"]
        self.assertEqual([c["args"] for c in value["tool_calls"]], [{"city": "Lima"}, {"city": "Oslo"}])
        self.assertEqual(value["usage"], {"input_tokens": 7, "output_tokens": 3})
        with open(out) as f:
            self.assertNotIn("abcd1234", f.read())  # the key was split across two deltas
        self.assertEqual(self.cli("replay", out, "-o", self.p("r")).returncode, 0)
        self.assertEqual(self.cli("diff", out, self.p("r"), "--fail-on", "drift,status").returncode, 0)

    def test_truncated_stream_is_a_failed_step_and_exit_2(self):
        code, _, _, out = self.record(stream(delta(content="half"), done=False))
        self.assertEqual(code, 2)
        _, steps, end = trace.load(out)
        self.assertEqual((steps[0]["response"]["ok"], end["status"]), (False, "error"))
        self.assertIn("malformed stream", steps[0]["response"]["error"])

    def test_streaming_can_be_rejected(self):
        _, status, seen, _ = self.record(TWO_CALLS, "--reject-streaming")
        self.assertEqual(status, 400)
        self.assertIn(b"--reject-streaming", seen)

    def test_anthropic_and_responses_assembly(self):
        events = [{"type": "message_start", "message": {"model": "m", "usage": {"input_tokens": 9, "output_tokens": 1}}},
                  {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "f", "input": {}}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"a":'}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '1}'}},
                  {"type": "message_delta", "usage": {"output_tokens": 4}}, {"type": "message_stop"}]
        data = "".join(f"event: {e['type']}\r\ndata: {json.dumps(e)}\r\n\r\n" for e in events).encode()
        out = sse.assemble("/v1/messages", data)
        self.assertEqual((out["content"][0]["input"], out["usage"]), ({"a": 1}, {"input_tokens": 9, "output_tokens": 4}))
        done = {"type": "response.completed", "response": {"output": [], "usage": {}}}
        self.assertEqual(sse.assemble("/v1/responses", stream(done, done=False)), done["response"])

    def test_malformed_streams_are_refused(self):
        for path, data in (("/v1/chat/completions", b"data: {oops\n\n"),
                           ("/v1/chat/completions", stream(delta(content="x"))),
                           ("/v1/messages", stream({"type": "message_start", "message": {}}, done=False)),
                           ("/v1/responses", stream({"type": "response.failed"})),
                           ("/v1/chat/completions", b"data: \xff\n\n")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                sse.assemble(path, data)

if __name__ == "__main__":
    unittest.main()
