import os, tempfile, unittest
from unittest import mock
from agentreplay import runtime, trace
from agentreplay.diff import diff
import examples.support_agent as agent

class E2E(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.p = lambda n: os.path.join(self.dir, n)
        os.environ["LEDGER"] = self.p("ledger")
        agent._attempts = 0
        runtime.record("examples.support_agent:run", "Refund A17", self.p("base"))

    def replay(self, name, overrides=None):
        boom = mock.Mock(side_effect=AssertionError("live call"))
        with mock.patch.object(agent, "LLM", boom), mock.patch.dict(agent.TOOLS, {k: boom for k in agent.TOOLS}):
            result = runtime.replay(self.p("base"), self.p(name), overrides)
        boom.assert_not_called()
        return result

    def test_strict_replay_is_identical_and_side_effect_free(self):
        self.assertEqual(self.replay("same")[0], "ok")
        self.assertIsNone(diff(self.p("base"), self.p("same"))["first_divergence"])
        with open(self.p("ledger")) as f:
            self.assertEqual(len(f.readlines()), 1)

    def test_fixed_tool_output_removes_the_loop(self):
        fix = {"tool_outputs": {"2": {"status": "delivered", "amount": 40}},
               "stubs": {"3": {"text": "", "tool_call": {"name": "issue_refund", "args": {"order_id": "A17", "amount": 40}}},
                         "5": {"text": "Refund issued.", "tool_call": None}}}
        self.assertEqual(self.replay("fixed", fix)[0], "ok")
        d = diff(self.p("base"), self.p("fixed"))
        self.assertEqual(d["first_divergence"]["seq"], 2)
        self.assertEqual((d["baseline"]["steps"], d["candidate"]["steps"]), (13, 5))
        self.assertLess(d["candidate"]["cost_usd"], d["baseline"]["cost_usd"])

    def test_new_request_without_stub_is_unresolved(self):
        self.assertEqual(self.replay("miss", {"model": "demo-small"})[0], "unresolved")

    def test_changed_input_is_drift(self):
        header, steps, _ = trace.load(self.p("base"))
        w = trace.Writer(self.p("bad"), **{k: header[k] for k in ("agent", "mode")}, input="Refund B2")
        for s in steps:
            w.emit(s)
        w.f.close()
        self.assertEqual(runtime.replay(self.p("bad"), self.p("out"))[0], "drift")

if __name__ == "__main__":
    unittest.main()
