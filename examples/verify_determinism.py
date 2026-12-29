"""py -m examples.verify_determinism TRACE [RUNS]
Replays TRACE in fresh processes, without API keys, each with a different hash seed."""
import importlib, json, os, subprocess, sys, tempfile
from agentreplay import runtime, trace as T

def child(source, out):
    header = T.load(source)[0]
    agent = importlib.import_module(header["agent"].split(":")[0])
    live, effects, target = [], [], os.path.realpath(out)

    def forbidden(*a, **k):
        live.append(1)
        raise runtime.Halt("live function called during replay")
    runtime.Context._live = forbidden  # covers ctx.llm, ctx.tool, ctx.effect
    agent.LLM = forbidden              # and direct calls that bypass ctx
    for name in agent.TOOLS:
        agent.TOOLS[name] = forbidden

    def audit(event, args):
        bad = event in ("socket.connect", "subprocess.Popen", "os.system", "os.remove", "os.rename", "os.mkdir")
        own = {target, target + ".lock", target + ".partial"}  # the replay's own output
        if event == "os.rename" and os.path.abspath(os.fsdecode(args[1])) == target:
            bad = os.path.abspath(os.fsdecode(args[0])) != target + ".partial"
        if event == "open" and not isinstance(args[0], int):
            path, mode, flags = args
            writing = any(c in mode for c in "wax+") if mode else flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
            bad = bool(writing) and os.path.abspath(os.fsdecode(path)) not in own
        if bad:
            effects.append(f"{event} {args[0]!r}")
            raise runtime.Halt(f"side effect during replay: {event}")
    sys.addaudithook(audit)
    status, _, error = runtime.replay(source, out)
    print("RESULT " + json.dumps({"status": status, "error": error, "live": len(live), "effects": effects}))

def view(path):
    _, steps, end = T.load(path)
    keys = ("kind", "name", "request_hash", "response", "usage", "cost_usd")
    return [{k: s[k] for k in keys} for s in steps], end.get("output")

def verify(source, runs=10):
    """Returns a list of problems; empty means every replay matched."""
    _, steps, end = T.load(source)
    if end.get("status") != "ok":
        return [f"baseline status is {end.get('status')}, not ok"]
    problems = [f"step {s['seq']}: stored request_hash does not match its request" for s in steps
                if T.digest(s["kind"], s["name"], s["request"]) != s["request_hash"]]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("AGENTREPLAY_") and not k.endswith("_API_KEY")}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(1, runs + 1):
            out = os.path.join(tmp, f"r{i}.jsonl")
            p = subprocess.run([sys.executable, "-m", "examples.verify_determinism", "--child", source, out],
                               env={**env, "PYTHONHASHSEED": str(i), "PYTHONDONTWRITEBYTECODE": "1"},
                               capture_output=True, text=True, errors="replace")
            line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
            if not line:
                problems.append(f"run {i}: crashed: {p.stderr[-300:]}")
                continue
            r = json.loads(line[7:])
            if r["status"] != "ok" or r["live"] or r["effects"]:
                problems.append(f"run {i}: {r}")
            elif view(out) != view(source):
                problems.append(f"run {i}: steps or output differ")
    return problems

if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        runs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        problems = verify(sys.argv[1], runs)
        print("\n".join(problems) or f"PASS: {runs}/{runs} replays identical, 0 live calls, "
              "0 side effects detected, request hashes verified")
        sys.exit(1 if problems else 0)
