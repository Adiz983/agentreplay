"""CI regression gate over a diff() result."""
CHECKS = ("drift", "loop", "tokens", "status", "reasoning")

def evaluate(d, checks, max_loop=None, max_token_delta=0.0, allow_stubbed=False,
             max_reasoning_delta=0.0):
    a, b, failures, skipped = d["baseline"], d["candidate"], [], []
    if "drift" in checks and (d["first_divergence"] or d["step_changes"] or a["output"] != b["output"]):
        f = d["first_divergence"]
        failures.append(f"drift: first divergence at step {f['seq']}" if f else "drift: final output differs")
    if "loop" in checks:
        x, y = a["max_repeated_tool_call"], b["max_repeated_tool_call"]
        if y > x:
            failures.append(f"loop: max repeated tool call rose {x} -> {y}")
        if max_loop is not None and y > max_loop:
            failures.append(f"loop: max repeated tool call {y} exceeds --max-loop {max_loop}")
    if "tokens" in checks:
        if (a["estimated_llm_calls"] or b["estimated_llm_calls"]) and not allow_stubbed:
            skipped.append("tokens: NOT CHECKED, stubbed llm calls are estimates (--allow-stubbed-fail overrides)")
        elif a["missing_usage_calls"] or b["missing_usage_calls"]:
            failures.append("tokens: cannot be measured, some llm calls have no usage")
        else:
            for k in ("input_tokens", "output_tokens"):
                if b[k] > a[k] * (1 + max_token_delta / 100):
                    failures.append(f"tokens: {k} {a[k]} -> {b[k]}, over the {max_token_delta:g}% limit")
    if "reasoning" in checks:
        x, y = a["reasoning_tokens"], b["reasoning_tokens"]
        if (a["estimated_llm_calls"] or b["estimated_llm_calls"]) and not allow_stubbed:
            skipped.append("reasoning: NOT CHECKED, stubbed llm calls have no measured reasoning count")
        elif b["hidden_thinking_calls"]:
            failures.append("reasoning: cannot be verified, the candidate has thinking with no token count")
        elif x is None or y is None:
            skipped.append("reasoning: NOT CHECKED, no reasoning count reported by "
                           + " or ".join(n for n, v in (("baseline", x), ("candidate", y)) if v is None))
        elif y > x * (1 + max_reasoning_delta / 100):
            failures.append(f"reasoning: reasoning_tokens {x} -> {y}, over the {max_reasoning_delta:g}% limit")
        elif a["reasoning_unreported_calls"] or b["reasoning_unreported_calls"]:
            skipped.append("reasoning: PARTLY CHECKED, some llm calls report no reasoning count")
    if "status" in checks and a["status"] == "ok" and b["status"] != "ok":
        failures.append(f"status: candidate is {b['status']}")
    return {"passed": not failures, "failures": failures, "skipped": skipped}
