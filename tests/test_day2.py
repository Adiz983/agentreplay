import io, json, os, tempfile, unittest
from unittest import mock
from agentreplay import runtime, trace
from agentreplay.diff import diff, summary

def reply(tool=None, args=None, text=None, cached=0):
    calls = [{"id": "random-xyz", "type": "function",
              "function": {"name": tool, "arguments": json.dumps(args)}}] if tool else None
    return {"choices": [{"message": {"content": text, "tool_calls": calls}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100,
                      "prompt_tokens_details": {"cached_tokens": cached}}}

REPLIES = [reply("list_filings", {"ticker": "ACME"}),
           reply("read_filing", {"filing_id": "ACME-10K"}, cached=600),
           reply(text="- concentration (ACME-10K)", cached=800)]

class Day2(unittest.TestCase):
    def record(self, model):
        d = tempfile.mkdtemp()
        self.base, self.out = os.path.join(d, "base"), os.path.join(d, "out")
        fake = [io.BytesIO(json.dumps(r).encode()) for r in REPLIES]
        with mock.patch.dict(os.environ, {"AGENTREPLAY_MODEL": model}, clear=True), \
             mock.patch("urllib.request.urlopen", side_effect=fake):
            self.assertEqual(runtime.record("examples.ticker_brief_agent:run", "ACME", self.base)[0], "ok")
        return [s for s in trace.load(self.base)[1] if s["kind"] == "llm"]

    def test_usage_and_cost(self):
        steps = self.record("gpt-4o-mini")
        self.assertEqual(steps[1]["usage"], {"input_tokens": 1000, "output_tokens": 100,
                                             "cached_input_tokens": 600})
        self.assertEqual({s["source"] for s in steps}, {"live"})
        # (uncached * 0.15 + cached * 0.075 + output * 0.60) / 1M
        for step, expected in zip(steps, (0.000210, 0.000165, 0.000150)):
            self.assertAlmostEqual(step["cost_usd"], expected, places=12)

    def test_unknown_model_cost_is_null(self):
        self.assertEqual([s["cost_usd"] for s in self.record("some-local-model")], [None] * 3)
        self.assertIsNone(summary(self.base)["cost_usd"])

    def test_replay_offline_without_keys_keeps_recorded_cost(self):
        self.record("gpt-4o-mini")
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.dict(trace.PRICES, {"gpt-4o-mini": (9, 9, 9)}), \
             mock.patch("urllib.request.urlopen", side_effect=AssertionError("live call")) as net:
            self.assertEqual(runtime.replay(self.base, self.out)[0], "ok")
        net.assert_not_called()
        d = diff(self.base, self.out)
        self.assertIsNone(d["first_divergence"])
        self.assertEqual(d["baseline"]["cost_usd"], d["candidate"]["cost_usd"])

if __name__ == "__main__":
    unittest.main()
