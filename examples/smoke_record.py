"""Record through the proxy against a fake local model, then replay. No API key or network needed.

    python examples/smoke_record.py [OUTPUT.jsonl]
"""
import json, os, socket, subprocess, sys, tempfile, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from agentreplay.proxy import LocalServer

KEY = "sk-" + "fake0123" * 3
with open(os.path.join(ROOT, "examples", "logs", "openai.json")) as f:
    LOG = json.load(f)

class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = LOG[1 if req["messages"][-1]["role"] == "tool" else 0]["response"]
        self.send_response(200)
        if req.get("stream"):
            message = reply["choices"][0]["message"]
            calls = [dict(c, index=i) for i, c in enumerate(message.get("tool_calls") or [])]
            chunks = [{"choices": [{"index": 0, "delta": {"content": message.get("content"), "tool_calls": calls},
                                    "finish_reason": "stop"}]}, {"choices": [], "usage": reply["usage"]}]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"
            self.send_header("Content-Type", "text/event-stream")
        else:
            body = json.dumps(reply).encode()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def main(out, stream=False):
    fake = LocalServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    port = free_port()
    proxy = subprocess.Popen([sys.executable, "-m", "agentreplay", "record", "--proxy", "--upstream",
                              f"http://127.0.0.1:{fake.server_port}", "--port", str(port), "--max-calls", "2",
                              "-o", out], cwd=ROOT)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # ignore system proxies
    try:
        deadline = time.monotonic() + 30
        while True:  # wait until the proxy is listening
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                if proxy.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("the proxy did not start")
                time.sleep(0.1)
        for entry in LOG:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         json.dumps({**entry["request"], "stream": stream}).encode(),
                                         {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
            opener.open(req, timeout=10).read()
        code = proxy.wait(timeout=20)
    finally:
        if proxy.poll() is None:
            proxy.kill()
        fake.shutdown()
    with open(out, encoding="utf-8") as f:
        assert KEY not in f.read(), "key leaked into trace"
    return code

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--stream"]
    path = os.path.abspath(args[0]) if args else os.path.join(tempfile.mkdtemp(), "proxy.jsonl")
    sys.exit(main(path, "--stream" in sys.argv))
