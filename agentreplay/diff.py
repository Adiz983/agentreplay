from collections import Counter
from . import trace as T

def changes(a, b, path=""):
    if a == b:
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        return [c for k in sorted(a.keys() | b.keys()) for c in changes(a.get(k), b.get(k), f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        pad = lambda x: x + [None] * (max(len(a), len(b)) - len(x))
        return [c for i, (x, y) in enumerate(zip(pad(a), pad(b))) for c in changes(x, y, f"{path}[{i}]")]
    return [(path.lstrip("."), a, b)]

def summary(path):
    _, steps, end = T.load(path)
    llm = [s for s in steps if s["kind"] == "llm"]
    used = [s["usage"] for s in llm if s["usage"]]
    costs = [s["cost_usd"] for s in steps]
    streak = best = 0
    prev = None
    for s in (s for s in steps if s["kind"] == "tool"):
        key = s["request_hash"]
        streak = streak + 1 if key == prev else 1
        prev, best = key, max(best, streak)
    return {"status": end["status"], "output": end.get("output"), "steps": len(steps), "llm_calls": len(llm),
            "input_tokens": sum(u["input_tokens"] for u in used),
            "output_tokens": sum(u["output_tokens"] for u in used),
            "cost_usd": None if None in costs else round(sum(costs), 6),
            "max_repeated_tool_call": best,
            "tool_calls": dict(Counter(s["name"] for s in steps if s["kind"] == "tool"))}

def diff(a_path, b_path):
    a_steps, b_steps = T.load(a_path)[1], T.load(b_path)[1]
    first = None
    for i in range(max(len(a_steps), len(b_steps))):
        a = a_steps[i] if i < len(a_steps) else None
        b = b_steps[i] if i < len(b_steps) else None
        view = lambda s: s and {k: s[k] for k in ("kind", "name", "request", "response")}
        if view(a) != view(b):
            first = {"seq": i + 1, "baseline": a and f"{a['kind']}:{a['name']}",
                     "candidate": b and f"{b['kind']}:{b['name']}",
                     "changes": changes(view(a) or {}, view(b) or {})}
            break
    return {"first_divergence": first, "baseline": summary(a_path), "candidate": summary(b_path)}

def render(d):
    a, b, f = d["baseline"], d["candidate"], d["first_divergence"]
    out = []
    if f:
        out.append(f"First divergence: step {f['seq']}  {f['baseline']} -> {f['candidate']}")
        out += [f"  {p}: {T.canon(x)[:90]} -> {T.canon(y)[:90]}" for p, x, y in f["changes"][:6]]
    else:
        out.append("No step divergence")
    out.append(f"\n{'metric':24}{'baseline':>12}{'candidate':>12}{'delta':>12}")
    for k in ("steps", "llm_calls", "input_tokens", "output_tokens", "cost_usd", "max_repeated_tool_call"):
        x, y = a[k], b[k]
        delta = "n/a" if x is None or y is None else f"{y - x:+.6f}" if k == "cost_usd" else f"{y - x:+}"
        out.append(f"{k:24}{x!s:>12}{y!s:>12}{delta:>12}")
    out.append(f"\nstatus: {a['status']} -> {b['status']}\ntool calls: {a['tool_calls']} -> {b['tool_calls']}")
    out.append(f"output: {a['output']!r} -> {b['output']!r}")
    if a["status"] != "ok" or b["status"] != "ok":
        out.append("WARNING: a run did not finish; totals are not comparable")
    return "\n".join(out)
