import json, os, subprocess, sys, tempfile, unittest
from agentreplay import runtime, trace
from agentreplay.files import LockBusy, lock
from agentreplay.redact import Redactor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)

def cli(*args):
    return run("-m", "agentreplay", *args)

class Day8(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p = lambda n: os.path.join(d.name, n)

    def record(self, mode):
        self.assertEqual(run("examples/quickstart_agent.py", "--mode", mode, "-o", self.p(mode)).returncode, 0)
        return self.p(mode)

    def write(self, name, *lines):
        with open(self.p(name), "w") as f:
            f.write("".join(json.dumps(x) + "\n" for x in lines))
        return self.p(name)

    def gate(self, base, candidate, policy, *extra):
        return cli("diff", base, candidate, "--policy", self.write("policy", policy), *extra)

    def test_each_invariant_and_exit_codes(self):
        base, bad = self.record("baseline"), self.record("regression")
        passing = {"max_tool_calls": 9, "tool_budgets": {"fetch_metric": 3}, "max_tokens": 10000,
                   "max_cost_usd": 1, "max_latency_ms": 1e9, "max_step_latency_ms": 1e9,
                   "forbidden_tools": ["rm"], "forbidden_sequences": [["check_threshold", "fetch_metric"]]}
        self.assertEqual(self.gate(base, bad, passing).returncode, 0)
        for key, value in {"max_tool_calls": 2, "tool_budgets": {"fetch_metric": 1}, "max_tokens": 100,
                           "max_cost_usd": 0.001, "max_latency_ms": 0, "max_step_latency_ms": 0,
                           "forbidden_tools": ["check_threshold"],
                           "forbidden_sequences": [["fetch_metric", "check_threshold"]]}.items():
            with self.subTest(key):
                p = self.gate(base, bad, {key: value})
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn(key + ":", p.stdout)
        a, b = (self.gate(base, bad, {"max_tool_calls": 2}, "--json").stdout for _ in range(2))
        self.assertEqual(a, b)
        self.assertEqual(self.gate(base, bad, {"max_tokns": 1}).returncode, 2)

    def test_replayed_latency_is_reported_as_unchecked(self):
        base = self.record("baseline")
        self.assertEqual(cli("replay", base, "-o", self.p("again")).returncode, 0)
        p = self.gate(base, self.p("again"), {"max_latency_ms": 1e9})
        self.assertIn("NOT CHECKED", p.stdout)

    def test_schema_errors_name_file_line_and_field(self):
        head = {"type": "run", "schema_version": 1}
        for rows, text in (([head, {"type": "step", "seq": 1}], ":2: missing field 'kind'"),
                           ([{"type": "run", "schema_version": 9}], "unsupported schema_version")):
            p = cli("validate", self.write("bad", *rows))
            self.assertEqual(p.returncode, 2)
            self.assertIn(text, p.stderr)
        self.assertEqual(cli("validate", self.write("old", {"type": "run", "schema": 1})).returncode, 0)

    def test_paths_and_agent_refs_are_normalized(self):
        want = "examples.quickstart_agent:run"
        for ref in (want, "examples/quickstart_agent.py:run", ".\\examples\\quickstart_agent.py:run"):
            self.assertEqual(runtime.normalize_ref(ref), want)

    def test_publish_is_atomic_and_locked(self):
        w = trace.Writer(self.p("t"))
        self.assertFalse(os.path.exists(self.p("t")))
        with self.assertRaises(LockBusy):
            trace.Writer(self.p("t"))
        w.f.close()
        self.assertTrue(os.path.exists(self.p("t")))
        with self.assertRaises(FileExistsError):
            trace.Writer(self.p("t"))
        with lock(self.p("t")), self.assertRaises(LockBusy):
            with lock(self.p("t"), timeout=0):
                pass

    def test_concurrent_writers_never_corrupt(self):
        code = ("import sys\nfrom agentreplay import trace\n"
                "w = trace.Writer(sys.argv[1])\nfor i in range(200): w.emit({'type': 'end', 'status': 'x'}) if i == 199 else None\nw.f.close()")
        procs = [subprocess.Popen([sys.executable, "-c", code, self.p("race")], cwd=ROOT,
                                  stderr=subprocess.DEVNULL) for _ in range(6)]
        self.assertEqual(sum(p.wait() == 0 for p in procs), 1)
        self.assertEqual(cli("validate", self.p("race")).returncode, 0)

    def test_redaction_edge_cases(self):
        data = {"a": [{"password": None, "pin_secret": 1234, "max_tokens": 50, "note": "id-42 ok"}],
                "h": "Bearer abc123def456ghi"}
        once = Redactor([r"id-\d+", r"[A-Z]{6,}"]).scrub(data)
        self.assertEqual(once, Redactor([r"id-\d+", r"[A-Z]{6,}"]).scrub(once))
        self.assertEqual(once["a"][0], {"password": None, "pin_secret": "[REDACTED:SECRET_FIELD]",
                                        "max_tokens": 50, "note": "[REDACTED:CUSTOM] ok"})
        self.assertEqual(once["h"], "Bearer [REDACTED:BEARER]")

if __name__ == "__main__":
    unittest.main()
