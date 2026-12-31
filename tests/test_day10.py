import io, json, os, tempfile, unittest
from unittest import mock
from agentreplay import runtime, trace
from agentreplay.adapters import importer, wire
from agentreplay.adapters.openai_compat import _messages
from agentreplay.diff import diff

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE = os.path.join(ROOT, "traces", "ticker-20261222-151441.jsonl")
AGENT = "examples.ticker_brief_agent:run"

def call(i, name, **args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

def reply(*calls, text=None):
    return {"choices": [{"message": {"content": text, "tool_calls": list(calls) or None}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

REPLIES = [reply(call("p1", "list_filings", ticker="ACME")),
           reply(call("p2", "read_filing", filing_id="ACME-10K"), call("p3", "read_filing", filing_id="ACME-8K")),
           reply(text="two flags")]

class Day10(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p = lambda n: os.path.join(d.name, n)

    def record(self):
        sent = []
        def fake(req, timeout):
            sent.append(json.loads(req.data))
            return io.BytesIO(json.dumps(REPLIES[len(sent) - 1]).encode())
        with mock.patch.dict(os.environ, {"AGENTREPLAY_MODEL": "m"}), mock.patch("urllib.request.urlopen", fake):
            self.assertEqual(runtime.record(AGENT, "ACME", self.p("base"))[0], "ok")
        return sent

    def test_two_tool_calls_in_one_reply(self):
        sent = self.record()
        history = sent[2]["messages"]
        self.assertEqual([c["id"] for c in history[-3]["tool_calls"]], ["call_2", "call_3"])
        self.assertEqual([m["tool_call_id"] for m in history[-2:]], ["call_2", "call_3"])
        kinds = [s["kind"] for s in trace.load(self.p("base"))[1]]
        self.assertEqual(kinds, ["effect", "effect", "llm", "tool", "llm", "tool", "tool", "llm"])
        self.assertEqual(runtime.replay(self.p("base"), self.p("again"))[0], "ok")
        self.assertIsNone(diff(self.p("base"), self.p("again"))["first_divergence"])

    def test_override_one_of_the_parallel_calls(self):
        self.record()
        change = {"tool_outputs": {"7": {"filing_id": "ACME-8K", "text": "nothing"}},
                  "stubs": {"8": {"text": "one flag"}}}
        self.assertEqual(runtime.replay(self.p("base"), self.p("o"), change)[:2], ("ok", "one flag"))
        self.assertEqual(diff(self.p("base"), self.p("o"))["first_divergence"]["seq"], 7)

    def test_parallel_calls_can_be_stubbed(self):
        self.record()
        calls = [{"name": "read_filing", "args": {"filing_id": f}} for f in ("ACME-8K", "ACME-10K")]
        change = {"stubs": {"5": {"tool_calls": calls}, "8": {"text": "done"}}}
        self.assertEqual(runtime.replay(self.p("base"), self.p("s"), change)[:2], ("ok", "done"))

    def test_builder_pairs_results_when_the_client_renames_ids(self):
        first = {"model": "m", "messages": [{"role": "user", "content": "go"}]}
        reads = [{"name": "read", "args": {"f": f}} for f in "ab"]
        second = {"model": "m", "messages": first["messages"] + _messages(
            {"system": "s", "messages": [{"role": "assistant", "tool_calls": reads},
                                         {"role": "tool", "content": "A"}, {"role": "tool", "content": "B"}]})[1:]}
        b = wire.Builder(self.p("w"))
        b.add(wire.parse("openai", first, reply(call("x9", "read", f="a"), call("x8", "read", f="b"))))
        b.add(wire.parse("openai", second, reply(text="ok")))
        b.finish()
        tools = [s for s in trace.load(self.p("w"))[1] if s["kind"] == "tool"]
        self.assertEqual([s["response"] for s in tools], [{"ok": True, "value": '"A"'}, {"ok": True, "value": '"B"'}])

    def test_batched_mcp_log(self):
        n = importer.import_log(os.path.join(ROOT, "examples", "logs", "mcp.json"), self.p("m"), "mcp")
        steps = trace.load(self.p("m"))[1]
        self.assertEqual(n, 2)
        self.assertIn("46%", steps[0]["response"]["value"]["content"][0]["text"])  # paired by id, not order
        self.assertEqual(runtime.replay(self.p("m"), self.p("r"))[0], "ok")
        self.assertIsNone(diff(self.p("m"), self.p("r"))["first_divergence"])

    @unittest.skipUnless(os.path.exists(FIXTURE), "committed fixture not present")
    def test_committed_single_call_trace_still_replays(self):
        self.assertEqual(runtime.replay(FIXTURE, self.p("old"))[0], "ok")
        self.assertIsNone(diff(FIXTURE, self.p("old"))["first_divergence"])

if __name__ == "__main__":
    unittest.main()
