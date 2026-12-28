"""Offline demo agent: fetch a mock metric, check a threshold, summarize. Fake model.

    python examples/quickstart_agent.py --mode baseline|regression -o traces/x.jsonl
"""
import argparse, json, os, sys

SYSTEM = "Fetch the metric, check it against the threshold, then summarize."

def run(ctx, question):
    messages = [{"role": "user", "content": question}]
    for _ in range(8):
        reply = ctx.llm("demo-large", SYSTEM, messages)
        call = reply["tool_call"]
        if not call:
            return reply["text"]
        result = ctx.tool(call["name"], call["args"])
        messages += [{"role": "assistant", "tool_call": call},
                     {"role": "tool", "name": call["name"], "content": result}]
    raise RuntimeError("no answer")

def LLM(request):
    done = [m["name"] for m in request["messages"] if m["role"] == "tool"]
    fetches = 3 if os.environ.get("QUICKSTART_MODE") == "regression" else 1  # regression: retry loop
    call, text = None, ""
    if done.count("fetch_metric") < fetches:
        call = {"name": "fetch_metric", "args": {"ticker": "ACME"}}
    elif "check_threshold" not in done:
        call = {"name": "check_threshold", "args": {"value": 46, "limit": 40}}
    else:
        text = "ACME customer concentration is 46%, over the 40% limit."
    reply = {"text": text, "tool_call": call}
    return {**reply, "usage": {"input_tokens": len(json.dumps(request)) // 4,
                               "output_tokens": len(json.dumps(reply)) // 4}}

def fetch_metric(ticker):  # the fake token shows redaction
    return {"ticker": ticker, "top_customer_pct": 46, "api_token": "demo-not-a-real-token"}

def check_threshold(value, limit):
    return {"breached": value > limit}

TOOLS = {"fetch_metric": fetch_metric, "check_threshold": check_threshold}

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from agentreplay import runtime
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("baseline", "regression"), default="baseline")
    p.add_argument("-o", required=True)
    a = p.parse_args()
    os.environ["QUICKSTART_MODE"] = a.mode  # read by the fake model only; replay never calls it
    status, output, error = runtime.record("examples.quickstart_agent:run", "Check ACME concentration", a.o)
    print(f"{status}: {error or output}")
    sys.exit(0 if status == "ok" else 2)
