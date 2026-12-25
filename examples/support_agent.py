"""Refund agent with a fake model. The lookup tool times out 4 times: a retry loop and cost spike."""
import json, os

SYSTEM = "You are a refund agent. Look up the order, then refund it."
_attempts = 0

def run(ctx, question):
    messages = [{"role": "user", "content": question}]
    for _ in range(10):
        reply = ctx.llm("demo-large", SYSTEM, messages)
        call = reply["tool_call"]
        if not call:
            return reply["text"]
        result = ctx.tool(call["name"], call["args"])
        messages += [{"role": "assistant", "tool_call": call},
                     {"role": "tool", "name": call["name"], "content": result}]
    return "gave up"

def LLM(request):
    last = request["messages"][-1]
    call, text = {"name": "lookup_order", "args": {"order_id": "A17"}}, ""
    if last["role"] == "tool" and last["content"].get("status") == "delivered":
        call = {"name": "issue_refund", "args": {"order_id": "A17", "amount": last["content"]["amount"]}}
    elif last["role"] == "tool" and last["content"].get("refunded"):
        call, text = None, "Refund issued."
    reply = {"text": text, "tool_call": call}
    return {**reply, "usage": {"input_tokens": len(json.dumps(request)) // 4,
                               "output_tokens": len(json.dumps(reply)) // 4}}

def lookup_order(order_id):
    global _attempts
    _attempts += 1
    if _attempts <= 4:
        return {"error": "upstream_timeout"}
    return {"status": "delivered", "amount": 40}

def issue_refund(order_id, amount):  # real side effect: must never run during replay
    with open(os.environ.get("LEDGER", "traces/ledger.txt"), "a") as f:
        f.write(f"refund {order_id} {amount}\n")
    return {"refunded": True}

TOOLS = {"lookup_order": lookup_order, "issue_refund": issue_refund}
