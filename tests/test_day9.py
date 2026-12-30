import json, os, subprocess, sys, tempfile, unittest
from unittest import mock
from agentreplay import trace
from agentreplay.proxy import LocalServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=60)

def cli(*args):
    return run("-m", "agentreplay", *args)

class Day9(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p = lambda n: os.path.join(d.name, n)

    def ok(self, *args):
        p = cli(*args)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p

    def pipeline(self, path):
        self.ok("validate", path)
        self.ok("redact", path, "-o", path + ".clean")
        self.ok("replay", path + ".clean", "-o", path + ".replay")
        self.ok("diff", path + ".clean", path + ".replay", "--fail-on", "drift,status")

    def load(self, log, fmt, *extra):
        out = self.p(fmt)
        self.ok("import", log, "--format", fmt, "-o", out, *extra)
        self.pipeline(out)
        return trace.load(out)[1]

    def test_openai_and_anthropic_imports(self):
        for fmt, cost in (("openai", True), ("anthropic", False)):
            with self.subTest(fmt):
                steps = self.load(f"examples/logs/{fmt}.json", fmt)
                self.assertEqual([s["kind"] for s in steps], ["llm", "tool", "llm"])
                self.assertEqual(steps[1]["request"], {"args": {"city": "Seattle"}})
                self.assertEqual(steps[2]["usage"]["input_tokens"], 80)
                self.assertEqual(steps[0]["cost_usd"] is not None, cost)  # unknown model stays null

    def test_responses_api_and_anthropic_cache_usage(self):
        log = self.p("log.json")
        with open(log, "w") as f:
            json.dump({"request": {"model": "gpt-4o-mini", "input": "hi"}, "response": {
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "yo"}]}],
                "usage": {"input_tokens": 9, "output_tokens": 2}}}, f)
        self.assertEqual(self.load(log, "openai")[0]["response"]["value"]["text"], "yo")
        with open(log, "w") as f:
            json.dump({"request": {"model": "m", "messages": []}, "response": {"content": [], "usage": {
                "input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": 20}}}, f)
        self.assertEqual(self.load(log, "anthropic")[0]["usage"]["input_tokens"], 25)

    def test_mapped_events(self):
        maps = ["type=kind", "name=tool", "input=in", "output=out", "model=attributes.gen_ai.request.model",
                "input_tokens=attributes.gen_ai.usage.input_tokens",
                "output_tokens=attributes.gen_ai.usage.output_tokens"]
        steps = self.load("examples/logs/events.ndjson", "jsonl-map", *[x for m in maps for x in ("--map", m)])
        self.assertEqual([(s["kind"], s["name"]) for s in steps], [("llm", "llm"), ("tool", "get_weather")])

    def test_malformed_input_exits_2_and_writes_nothing(self):
        for i, text in enumerate(("{not json", "[]", '{"request": {}}',
                                  '{"request": {"model": "m", "messages": []}, "response": {}}')):
            with self.subTest(text):
                with open(self.p("bad"), "w") as f:
                    f.write(text)
                p = cli("import", self.p("bad"), "--format", "openai", "-o", self.p(f"out{i}"))
                self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                self.assertNotIn("Traceback", p.stderr)
                self.assertFalse(os.path.exists(self.p(f"out{i}")))

    def test_server_starts_without_a_hostname_lookup(self):
        with mock.patch("socket.getfqdn", side_effect=AssertionError("slow DNS lookup")):
            LocalServer(("127.0.0.1", 0), None).server_close()

    def test_proxy_records_redacts_and_replays(self):
        out = self.p("proxy.jsonl")
        p = run("examples/smoke_record.py", out)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        steps = trace.load(out)[1]
        self.assertEqual([s["kind"] for s in steps], ["llm", "tool", "llm"])
        self.assertIsNotNone(steps[0]["latency_ms"])
        with open(out) as f:
            text = f.read()
        self.assertNotIn("sk-fake", text)
        self.assertNotIn("Authorization", text)
        self.pipeline(out)

if __name__ == "__main__":
    unittest.main()
