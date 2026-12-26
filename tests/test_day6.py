import json, os, subprocess, sys, tempfile, unittest
from unittest import mock
from agentreplay import runtime, trace

KEY, PASS = "sk-" + "a1b2" * 6, "hunter2-hunter2"  # fake, built so scanners ignore them
TOOLS = {}
STEPS = [("search", {"api_key": "plain-value-123"}), ("search", {"api_key": "plain-value-123"})]

def LLM(request):
    n = sum(m["role"] == "tool" for m in request["messages"])
    call = {"name": "search", "args": {"api_key": "plain-value-123"}} if n < int(os.environ["CALLS"]) else None
    return {"text": "" if call else "done " + KEY, "tool_call": call,
            "usage": {"input_tokens": 100 * (n + 1), "output_tokens": 5}}

def search(api_key):
    if os.environ.get("BOOM"):
        raise RuntimeError("Authorization: Bearer abc123def456")
    return {"nested": [{"password": PASS, "note": f"header Bearer abc123def456, pw {PASS}, ticket-XY99"}]}

TOOLS["search"] = search

def run(ctx, question):
    messages = [{"role": "user", "content": question}]
    while True:
        reply = ctx.llm("m", "s", messages)
        if not reply["tool_call"]:
            return reply["text"]
        result = ctx.tool("search", reply["tool_call"]["args"])
        messages += [{"role": "assistant", "tool_call": reply["tool_call"]},
                     {"role": "tool", "name": "search", "content": result}]

def cli(*args):
    return subprocess.run([sys.executable, "-m", "agentreplay", *args], capture_output=True, text=True)

class Day6(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.p = lambda n: os.path.join(self.dir, n)

    def record(self, name, calls=1, boom="", **kw):
        with mock.patch.dict(os.environ, {"CALLS": str(calls), "BOOM": boom}):
            runtime.record("tests.test_day6:run", "use " + KEY, self.p(name), **kw)
        return self.p(name)

    def read(self, path):
        with open(path, encoding="utf-8") as f:
            return f.read()

    def assert_clean_and_replayable(self, path, patterns=()):
        text = self.read(path)
        for secret in (KEY, PASS, "plain-value-123", "abc123def456"):
            self.assertNotIn(secret, text)
        self.assertEqual(runtime.replay(path, path + ".replay", patterns=patterns)[0], "ok")

    def test_redact_known_tokens_and_secret_keys(self):
        self.assert_clean_and_replayable(self.record("live", redact=True))
        p = cli("redact", self.record("raw"), "-o", self.p("clean"))
        self.assertIn("SECRET_FIELD=", p.stderr)
        self.assert_clean_and_replayable(self.p("clean"))
        self.assertNotIn("abc123def456", self.read(self.record("err", boom="1", redact=True)))

    def test_redact_custom_regex_and_in_place(self):
        path = self.record("raw")
        self.assertEqual(cli("redact", path, "--in-place", "--pattern", r"ticket-\w+").returncode, 0)
        self.assertNotIn("ticket-XY99", self.read(path))
        self.assert_clean_and_replayable(path, [r"ticket-\w+"])
        self.assertFalse([f for f in os.listdir(self.dir) if f.endswith(".tmp")])

    def test_diff_fail_on_drift_and_status(self):
        a, more = self.record("a"), self.record("more", calls=2)
        self.assertEqual(cli("diff", a, a, "--fail-on", "drift,status").returncode, 0)
        self.assertEqual(cli("diff", a, more, "--fail-on", "drift").returncode, 1)
        self.assertEqual(cli("diff", a, self.record("err", boom="1"), "--fail-on", "status").returncode, 1)
        with open(self.p("cut"), "w") as f:  # crash mid-write
            f.write("".join(self.read(a).splitlines(True)[:3]) + '{"type": "st')
        self.assertIn("truncated", cli("diff", a, self.p("cut"), "--fail-on", "status").stdout)

    def test_diff_fail_on_loop_and_tokens(self):
        a, loop = self.record("a"), self.record("loop", calls=3)
        self.assertEqual(cli("diff", a, loop, "--fail-on", "loop").returncode, 1)
        self.assertEqual(cli("diff", a, loop, "--fail-on", "tokens").returncode, 1)
        self.assertEqual(cli("diff", a, loop, "--fail-on", "tokens", "--max-token-delta", "1000").returncode, 0)
        with mock.patch.dict(os.environ, {"CALLS": "1"}):
            stub = {"stubs": {"3": {"text": "x", "usage": {"input_tokens": 9999, "output_tokens": 9}}}}
            runtime.replay(a, self.p("stub"), stub)
        p = cli("diff", a, self.p("stub"), "--fail-on", "tokens")
        self.assertEqual(p.returncode, 0)
        self.assertIn("NOT CHECKED", p.stdout)
        self.assertEqual(cli("diff", a, self.p("stub"), "--fail-on", "tokens", "--allow-stubbed-fail").returncode, 1)

    def test_diff_fail_on_json_output(self):
        p = cli("diff", self.record("a"), self.record("b", calls=2), "--json", "--fail-on", "drift")
        self.assertEqual(p.returncode, 1)
        self.assertFalse(json.loads(p.stdout)["gate"]["passed"])

if __name__ == "__main__":
    unittest.main()
