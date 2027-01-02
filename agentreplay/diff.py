from collections import Counter
from difflib import SequenceMatcher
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

def _label(s):
    return (s["kind"], s["name"])

def _key(s):
    """What a step did, ignoring growing context: used to line up two runs."""
    if s["kind"] == "tool":
        what = s["request"]["args"]
    elif s["kind"] == "llm" and s["response"]["ok"]:
        value = s["response"]["value"]
        what = value.get("tool_calls") or value.get("tool_call") or "final"
    else:
        what = None
    return T.canon([*_label(s), what])

def _changed(a, b):
    args = [{"path": p, "before": x, "after": y}
            for p, x, y in changes(a["request"].get("args"), b["request"].get("args"), "args")]
    fields = [f"request.{k}" for k in sorted(a["request"].keys() | b["request"].keys())
              if k != "args" and a["request"].get(k) != b["request"].get(k)]
    x, y = (s["response"].get("value") for s in (a, b))
    if a["kind"] == "llm" and isinstance(x, dict) and isinstance(y, dict):
        fields += [f"response.{k}" for k in ("text", "tool_call", "tool_calls") if x.get(k) != y.get(k)]
    elif a["response"] != b["response"]:
        fields.append("response")
    if not args and not fields:
        return None
    return {"op": "changed", "baseline_seq": a["seq"], "candidate_seq": b["seq"],
            "kind": a["kind"], "name": a["name"], "args": args, "fields": fields}

def _one_sided(op, s):
    return {"op": op, "baseline_seq": s["seq"] if op == "removed" else None,
            "candidate_seq": s["seq"] if op == "added" else None, "kind": s["kind"], "name": s["name"]}

def align(a_steps, b_steps):
    out, same = [], 0
    # pin the identical opening steps, or a retry loop can match them to a later repetition
    for a, b in zip(a_steps, b_steps):
        if _key(a) != _key(b) or _changed(a, b):
            break
        same += 1
    a_steps, b_steps = a_steps[same:], b_steps[same:]
    matcher = SequenceMatcher(None, [_key(s) for s in a_steps], [_key(s) for s in b_steps], autojunk=False)
    for tag, i, j, k, l in matcher.get_opcodes():
        left, right = a_steps[i:j], b_steps[k:l]
        if tag == "equal":
            out += filter(None, map(_changed, left, right))
            continue
        # inside a replaced block, pair steps of the same kind and name (e.g. changed arguments)
        pairs = SequenceMatcher(None, [_label(s) for s in left], [_label(s) for s in right], autojunk=False)
        for t, m, n, o, q in pairs.get_opcodes():
            if t == "equal":
                out += filter(None, map(_changed, left[m:n], right[o:q]))
            else:
                out += [_one_sided("removed", s) for s in left[m:n]]
                out += [_one_sided("added", s) for s in right[o:q]]
    return out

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
    reported = [u for u in (s["usage"] for s in llm if s["source"] != "stub") if u and "reasoning_tokens" in u]
    thought = sum(u["reasoning_tokens"] for u in reported) if reported else None
    out_of = sum(u["output_tokens"] for u in reported)
    reasoning = {"reasoning_tokens": thought,
                 "reasoning_ratio": round(thought / out_of, 4) if out_of else None,
                 "reasoning_unreported_calls": sum(1 for s in llm if s["source"] != "stub") - len(reported),
                 "hidden_thinking_calls": sum(1 for u in used if u.get("reasoning_unreported"))}
    return {**reasoning, "status": end["status"], "output": end.get("output"), "steps": len(steps), "llm_calls": len(llm),
            "input_tokens": sum(u["input_tokens"] for u in used),
            "output_tokens": sum(u["output_tokens"] for u in used),
            "estimated_llm_calls": sum(1 for s in llm if s["source"] == "stub"
                                       or (s["usage"] or {}).get("estimated")),
            "missing_usage_calls": len(llm) - len(used),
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
    a, b = summary(a_path), summary(b_path)
    warnings = []
    for side, x in (("baseline", a), ("candidate", b)):
        if x["status"] != "ok":
            warnings.append(f"{side} did not finish ({x['status']}); totals are not comparable")
        if x["estimated_llm_calls"]:
            warnings.append(f"{side}: {x['estimated_llm_calls']} of {x['llm_calls']} llm calls are stubbed, so "
                            "~ token and cost figures are not measured and their deltas are not savings")
        if x["missing_usage_calls"]:
            warnings.append(f"{side}: {x['missing_usage_calls']} llm calls have no token usage; token totals are low")
    return {"first_divergence": first, "step_changes": align(a_steps, b_steps), "warnings": warnings,
            "baseline": a, "candidate": b}

def _short(v):
    text = T.canon(v)
    return text if len(text) <= 90 else text[:87] + "..."

def _step_lines(items):
    out, i = [], 0
    while i < len(items):
        c = items[i]
        if c["op"] == "changed":
            where = f"  ~ {c['baseline_seq']} -> {c['candidate_seq']}  {c['kind']}:{c['name']}"
            out.append(where + (f"  ({', '.join(c['fields'])})" if c["fields"] else ""))
            out += [f"      {x['path']}: {_short(x['before'])} -> {_short(x['after'])}" for x in c["args"]]
            i += 1
            continue
        group = [c]
        while i + len(group) < len(items) and items[i + len(group)]["op"] == c["op"]:
            group.append(items[i + len(group)])
        side = "baseline_seq" if c["op"] == "removed" else "candidate_seq"
        counts = Counter(f"{g['kind']}:{g['name']}" for g in group)
        out.append(f"  {'-' if c['op'] == 'removed' else '+'} {c['op']} {len(group)} "
                   f"(steps {', '.join(str(g[side]) for g in group)}): "
                   + ", ".join(f"{k} x{n}" for k, n in counts.items()))
        i += len(group)
    return out

def render(d):
    a, b, f = d["baseline"], d["candidate"], d["first_divergence"]
    out = []
    if f:
        out.append(f"First divergence: step {f['seq']}  {f['baseline']} -> {f['candidate']}")
        out += [f"  {p}: {_short(x)} -> {_short(y)}" for p, x, y in f["changes"][:6]]
        out.append("\nStep changes (baseline -> candidate):")
        out += _step_lines(d["step_changes"])
    else:
        out.append("No step divergence")
    out.append(f"\n{'metric':24}{'baseline':>12}{'candidate':>12}{'delta':>12}")
    for k in ("steps", "llm_calls", "input_tokens", "output_tokens", "reasoning_tokens", "cost_usd",
              "max_repeated_tool_call"):
        x, y = a[k], b[k]
        delta = "n/a" if x is None or y is None else f"{y - x:+.6f}" if k == "cost_usd" else f"{y - x:+}"
        unsure = k in ("input_tokens", "output_tokens", "reasoning_tokens", "cost_usd")
        mark = lambda v, est: f"~{v}" if unsure and est and v not in (None, "n/a") else str(v)
        ea, eb = a["estimated_llm_calls"], b["estimated_llm_calls"]
        out.append(f"{k:24}{mark(x, ea):>12}{mark(y, eb):>12}{mark(delta, ea or eb):>12}")
    out.append(f"\nstatus: {a['status']} -> {b['status']}\ntool calls: {a['tool_calls']} -> {b['tool_calls']}")
    out.append(f"output: {a['output']!r} -> {b['output']!r}")
    out += [f"WARNING: {w}" for w in d["warnings"]]
    return "\n".join(out)
