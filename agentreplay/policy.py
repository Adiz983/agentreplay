"""Deterministic invariant checks on a candidate trace, from a JSON policy file."""
import json
from collections import Counter

LIMITS = ("max_tool_calls", "max_tokens", "max_cost_usd", "max_latency_ms", "max_step_latency_ms",
          "max_reasoning_tokens", "max_reasoning_ratio")
KEYS = {*LIMITS, "tool_budgets", "forbidden_tools", "forbidden_sequences"}

def load_policy(path):
    with open(path, encoding="utf-8-sig") as f:
        p = json.load(f)
    if not isinstance(p, dict) or not p or set(p) - KEYS:
        raise ValueError(f"policy must be a non-empty object with keys from {sorted(KEYS)}")
    number = lambda v: type(v) in (int, float) and v >= 0
    strings = lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v)
    for k, v in p.items():
        if k in LIMITS:
            ok = number(v) and (k != "max_reasoning_ratio" or v <= 1)
        elif k == "tool_budgets":
            ok = isinstance(v, dict) and all(number(x) for x in v.values())
        elif k == "forbidden_tools":
            ok = strings(v)
        else:
            ok = isinstance(v, list) and all(strings(x) and len(x) >= 2 for x in v)
        if not ok:
            raise ValueError(f"policy key '{k}' has an invalid value")
    return p

def check(steps, status, p, allow_stubbed=False):
    failures, skipped = [], []
    tools = [s for s in steps if s["kind"] == "tool"]
    names, llm = [s["name"] for s in tools], [s for s in steps if s["kind"] == "llm"]
    if status != "ok":  # an unfinished run would pass every ceiling by doing less
        failures.append(f"status: candidate is {status}")
    if "max_tool_calls" in p and len(tools) > p["max_tool_calls"]:
        failures.append(f"max_tool_calls: {len(tools)} > {p['max_tool_calls']}")
    counts = Counter(names)
    for name, limit in sorted(p.get("tool_budgets", {}).items()):
        if counts[name] > limit:
            failures.append(f"tool_budgets: {name} called {counts[name]} times > {limit}")
    for name in sorted(set(p.get("forbidden_tools", [])) & set(names)):
        failures.append(f"forbidden_tools: {name} at step {tools[names.index(name)]['seq']}")
    for seq in p.get("forbidden_sequences", []):  # consecutive tool calls
        for i in range(len(names) - len(seq) + 1):
            if names[i:i + len(seq)] == seq:
                failures.append(f"forbidden_sequences: {' -> '.join(seq)} from step {tools[i]['seq']}")
                break

    def ceiling(key, values, stubbed=False):
        """values: one per relevant step, None where unmeasured."""
        if key not in p:
            return
        total = round(sum(v for v, s in values if v is not None and (allow_stubbed or not s)), 9)
        if total > p[key]:
            failures.append(f"{key}: {total} > {p[key]}")
        elif any(s for _, s in values) and not allow_stubbed:
            skipped.append(f"{key}: NOT CHECKED, stubbed llm calls are estimates")
        elif any(v is None for v, _ in values):
            failures.append(f"{key}: cannot be verified, some llm calls have no data")

    stub = lambda s: s["source"] == "stub"
    ceiling("max_tokens", [((u["input_tokens"] + u["output_tokens"]) if (u := s.get("usage")) else None, stub(s))
                           for s in llm])
    ceiling("max_cost_usd", [(s.get("cost_usd"), stub(s)) for s in llm])

    if "max_reasoning_tokens" in p or "max_reasoning_ratio" in p:
        measured = [s["usage"] for s in llm if s.get("usage") and (allow_stubbed or not stub(s))]
        reported = [u for u in measured if "reasoning_tokens" in u]
        thought, out_of = sum(u["reasoning_tokens"] for u in reported), sum(u["output_tokens"] for u in reported)
        values = {"max_reasoning_tokens": thought, "max_reasoning_ratio": round(thought / out_of, 4) if out_of else 0}
        for key, value in values.items():
            if key not in p:
                continue
            if value > p[key]:
                failures.append(f"{key}: {value} > {p[key]}")
            elif any(u.get("reasoning_unreported") for u in measured):
                failures.append(f"{key}: cannot be verified, thinking with no token count")
            elif len(reported) < len(llm):
                skipped.append(f"{key}: NOT CHECKED for {len(llm) - len(reported)} llm calls without a measured count")

    timed = [s for s in steps if s["source"] == "live" and s.get("latency_ms") is not None]
    for key, value in (("max_latency_ms", round(sum(s["latency_ms"] for s in timed), 2)),
                       ("max_step_latency_ms", max((s["latency_ms"] for s in timed), default=0))):
        if key in p:
            if value > p[key]:
                failures.append(f"{key}: {value} > {p[key]}")
            elif len(timed) < len(steps):  # replayed steps carry no real latency
                skipped.append(f"{key}: NOT CHECKED for {len(steps) - len(timed)} steps without live latency")
    return failures, skipped
