import os, tempfile, unittest
from unittest import mock
from agentreplay import runtime, trace
from examples.verify_determinism import verify
import examples.support_agent as support

class Day3(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.p = lambda n: os.path.join(self.dir, n)
        patch = mock.patch.dict(os.environ, {"LEDGER": self.p("ledger"), "LEAK": self.p("leak")})
        patch.start()
        self.addCleanup(patch.stop)

    def record(self, agent, user_input):
        runtime.record(agent, user_input, self.p("base"))
        return self.p("base")

    def read(self, name):
        with open(self.p(name)) as f:
            return f.read()

    def test_replays_match_and_ledger_is_untouched(self):
        support._attempts = 0
        base = self.record("examples.support_agent:run", "Refund A17")
        before = self.read("ledger")
        self.assertEqual(verify(base, 3), [])
        self.assertEqual(self.read("ledger"), before)

    def test_unguarded_randomness_is_reported(self):
        self.assertIn("final output differs", verify(self.record("tests.leaky_agent:run", "uuid"), 1)[0])

    def test_unguarded_write_is_blocked(self):
        base = self.record("tests.leaky_agent:run", "write")
        self.assertIn("side effect", verify(base, 1)[0])
        self.assertEqual(self.read("leak"), "x")  # only the recording wrote

    def test_hash_ignores_dict_order_but_not_values(self):
        h = lambda args: trace.digest("tool", "t", {"args": args})
        self.assertEqual(h({"a": 1, "b": 2}), h({"b": 2, "a": 1}))
        self.assertNotEqual(h({"a": 1}), h({"a": 2}))
        with self.assertRaises(ValueError):
            h({"a": float("nan")})

if __name__ == "__main__":
    unittest.main()
