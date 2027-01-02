import json, os, subprocess, sys, tempfile, unittest
from agentreplay import trace
from agentreplay.adapters import sse, wire

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUEST = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}

def chat(reasoning=None, out=100):
    usage = {"prompt_tokens": 10, "completion_tokens": out}
    if reasoning is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return {"choices": [{"message": {"content": "hello"}}], "usage": usage}

def claude(thinking_tokens=None):
    usage = {"input_tokens": 10, "output_tokens": 100}
    if thinking_tokens is not None:
        usage["output_tokens_details"] = {"thinking_tokens": thinking_tokens}
    return {"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "hello"}], "usage": usage}

def usage_of(fmt, response):
    return wire.response_parts(fmt, response)[2]

class Day12(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir, self.n = d.name, 0

    def write(self, *responses, fmt="openai"):
        self.n += 1
        path = os.path.join(self.dir, f"{self.n}.jsonl")
        b = wire.Builder(path)
        for r in responses:
            b.add(wire.parse(fmt, REQUEST, r))
        b.finish()
        return path

    def diff(self, a, b, *args, policy=None):
        if policy:
            with open(os.path.join(self.dir, "policy"), "w") as f:
                json.dump(policy, f)
            args += ("--policy", f.name)
        return subprocess.run([sys.executable, "-m", "agentreplay", "diff", a, b, *args], cwd=ROOT,
                              capture_output=True, text=True, timeout=60)

    def test_chat_responses_and_anthropic_counts(self):
        self.assertEqual(usage_of("openai", chat(80))["reasoning_tokens"], 80)
        self.assertNotIn("reasoning_tokens", usage_of("openai", chat()))
        self.assertEqual(usage_of("openai", chat(0))["reasoning_tokens"], 0)
        responses = {"output": [], "usage": {"input_tokens": 1, "output_tokens": 9,
                                             "output_tokens_details": {"reasoning_tokens": 7}}}
        self.assertEqual(usage_of("openai", responses)["reasoning_tokens"], 7)
        self.assertEqual(usage_of("anthropic", claude(60))["reasoning_tokens"], 60)
        self.assertTrue(usage_of("anthropic", claude())["reasoning_unreported"])

    def test_streams_keep_the_count(self):
        lines = lambda *c: "".join(f"data: {json.dumps(x)}\n\n" for x in c).encode() + b"data: [DONE]\n\n"
        data = lines({"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]},
                     {"choices": [], "usage": chat(90)["usage"]})
        self.assertEqual(usage_of("openai", sse.assemble("/v1/chat/completions", data))["reasoning_tokens"], 90)
        data = lines({"type": "message_start", "message": {"usage": {"input_tokens": 5, "output_tokens": 1}}},
                     {"type": "message_delta", "usage": claude(40)["usage"]}, {"type": "message_stop"}).replace(b"data: [DONE]\n\n", b"")  # Anthropic sends none
        self.assertEqual(usage_of("anthropic", sse.assemble("/v1/messages", data))["reasoning_tokens"], 40)

    def test_diff_table_and_show(self):
        a, b = self.write(chat(10)), self.write(chat(90))
        row = [x for x in self.diff(a, b).stdout.splitlines() if x.startswith("reasoning_tokens")][0]
        self.assertEqual(row.split()[1:], ["10", "90", "+80"])
        shown = subprocess.run([sys.executable, "-m", "agentreplay", "show", b], cwd=ROOT,
                               capture_output=True, text=True).stdout
        self.assertIn("reasoning=90", shown)

    def test_policy_limits(self):
        a = self.write(chat(90))
        for policy in ({"max_reasoning_tokens": 50}, {"max_reasoning_ratio": 0.5}):
            p = self.diff(a, a, policy=policy)
            self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertEqual(self.diff(a, a, policy={"max_reasoning_tokens": 90, "max_reasoning_ratio": 0.9}).returncode, 0)
        self.assertEqual(self.diff(a, a, policy={"max_reasoning_ratio": 2}).returncode, 2)
        hidden = self.write(claude(), fmt="anthropic")
        self.assertIn("cannot be verified", self.diff(hidden, hidden, policy={"max_reasoning_tokens": 5}).stdout)

    def test_fail_on_reasoning(self):
        low, high = self.write(chat(100, 200)), self.write(chat(150, 200))
        self.assertEqual(self.diff(low, high, "--fail-on", "reasoning").returncode, 1)
        self.assertEqual(self.diff(low, high, "--fail-on", "reasoning", "--max-reasoning-delta", "50").returncode, 0)
        self.assertEqual(self.diff(low, high, "--max-reasoning-delta", "5").returncode, 2)

    def test_traces_without_the_field_still_work(self):
        a = self.write(chat())
        self.assertNotIn("reasoning_tokens", trace.load(a)[1][0]["usage"])
        p = self.diff(a, a, "--fail-on", "reasoning,drift")
        self.assertEqual(p.returncode, 0)
        self.assertIn("NOT CHECKED", p.stdout)

if __name__ == "__main__":
    unittest.main()
