import json, os, subprocess, sys, tempfile, unittest
from agentreplay import trace
from agentreplay.diff import diff, render

def llm(tool=None, args=None, source="live", tokens=10):
    call = tool and {"name": tool, "args": args}
    usage = {"input_tokens": tokens, "output_tokens": 1}
    return ("llm", "llm", {"model": "m"}, {"text": "" if tool else "done", "tool_call": call, "usage": usage}, source)

def tool(name, **args):
    return ("tool", name, {"args": args}, {"ok": 1}, "live")

class Day5(unittest.TestCase):
    def setUp(self):
        self.dir, self.n = tempfile.mkdtemp(), 0

    def write(self, *steps):
        self.n += 1
        path = os.path.join(self.dir, f"{self.n}.jsonl")
        w = trace.Writer(path)
        for seq, (kind, name, request, value, source) in enumerate(steps, 1):
            w.emit({"type": "step", "seq": seq, "kind": kind, "name": name, "request": request,
                    "request_hash": trace.digest(kind, name, request), "response": {"ok": True, "value": value},
                    "usage": value["usage"] if kind == "llm" else None, "source": source, "cost_usd": 0.0})
        w.emit({"type": "end", "status": "ok", "output": "done"})
        w.f.close()
        return path

    def test_removed_and_added_steps_realign(self):
        loop = [llm("get", {"id": 1}), tool("get", id=1)]
        long, short = self.write(*loop * 3, llm()), self.write(*loop, llm())
        removed = diff(long, short)["step_changes"]
        self.assertEqual([(c["op"], c["baseline_seq"]) for c in removed], [("removed", n) for n in (3, 4, 5, 6)])
        self.assertEqual({c["op"] for c in diff(short, long)["step_changes"]}, {"added"})

    def test_changed_tool_arguments(self):
        a = self.write(llm("search", {"q": "old"}), tool("search", q="old"), llm())
        b = self.write(llm("search", {"q": "new"}), tool("search", q="new"), llm())
        d = diff(a, b)
        self.assertEqual([c["op"] for c in d["step_changes"]], ["changed", "changed"])
        self.assertEqual(d["step_changes"][1]["args"], [{"path": "args.q", "before": "old", "after": "new"}])
        self.assertIn('args.q: "old" -> "new"', render(d))

    def test_stubbed_tokens_are_flagged(self):
        d = diff(self.write(llm(tokens=600)), self.write(llm(source="stub", tokens=300)))
        self.assertEqual(d["candidate"]["estimated_llm_calls"], 1)
        self.assertIn("not savings", d["warnings"][0])
        self.assertIn("~-300", render(d))

    def test_json_cli(self):
        a, b = self.write(tool("t", n=1)), self.write(tool("t", n=2))
        for other, code in ((a, 0), (b, 1)):
            p = subprocess.run([sys.executable, "-m", "agentreplay", "diff", a, other, "--json"],
                               capture_output=True, text=True)
            d = json.loads(p.stdout)
            self.assertEqual((p.returncode, len(d["step_changes"]), d["warnings"]), (code, code, []))

if __name__ == "__main__":
    unittest.main()
