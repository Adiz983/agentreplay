import os, tempfile, unittest
from unittest import mock
from agentreplay import runtime, trace
import examples.support_agent as support

OK_ORDER = {"status": "delivered", "amount": 40}
DONE = {"text": "Stopped."}

class Day4(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        patch = mock.patch.dict(os.environ, {"LEDGER": os.path.join(self.dir, "ledger")})
        patch.start()
        self.addCleanup(patch.stop)
        support._attempts = 0
        self.base = os.path.join(self.dir, "base")
        runtime.record("examples.support_agent:run", "Refund A17", self.base)
        self.n = 0

    def replay(self, overrides):
        self.n += 1
        out = os.path.join(self.dir, str(self.n))
        status, _, error = runtime.replay(self.base, out, overrides)
        return status, error, trace.load(out)[1]

    def assert_prefix_unchanged(self, steps, start):
        old = trace.load(self.base)[1]
        for a, b in zip(old[:start - 1], steps[:start - 1]):
            self.assertEqual((a["request_hash"], a["response"]), (b["request_hash"], b["response"]))
            self.assertEqual(b["source"], "recorded")

    def test_tool_override_then_missing_stub_names_the_step(self):
        status, error, steps = self.replay({"tool_outputs": {"2": OK_ORDER}})
        self.assertEqual((status, steps[1]["source"]), ("unresolved", "override"))
        self.assertIn("step 3", error)
        self.assertIn("stubs.3", error)
        self.assertIn("messages", error)

    def test_system_override_from_step(self):
        status, _, steps = self.replay({"from_step": 3, "system": "Be brief.", "stubs": {"3": DONE}})
        self.assertEqual((status, len(steps)), ("ok", 3))
        self.assert_prefix_unchanged(steps, 3)
        self.assertEqual(steps[2]["request"]["system"], "Be brief.")

    def test_model_override_from_step(self):
        status, error, _ = self.replay({"from_step": 5, "model": "demo-small"})
        self.assertEqual(status, "unresolved")
        self.assertIn("stubs.5", error)
        status, _, steps = self.replay({"from_step": 13, "model": "demo-small", "stubs": {"13": DONE}})
        self.assertEqual(status, "ok")
        self.assert_prefix_unchanged(steps, 13)
        self.assertEqual(steps[12]["request"]["model"], "demo-small")

    def test_unapplied_override_is_not_ok(self):
        status, error, _ = self.replay({"stubs": {"99": DONE}})
        self.assertEqual(status, "invalid")
        self.assertIn("stubs.99", error)

    def test_bad_overrides_are_rejected(self):
        for bad in ({"prompt": "x"}, {"from_step": 5, "stubs": {"3": DONE}}, {"from_step": 4},
                    {"model": ""}, {"from_step": 0, "model": "demo-small"},
                    {"tool_outputs": {"2": 1}, "stubs": {"2": 1}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.replay(bad)

if __name__ == "__main__":
    unittest.main()
