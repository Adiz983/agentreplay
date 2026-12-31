"""Read-only agent: reads mock filings for a fictional ticker and summarizes risk flags."""
import os
from datetime import date
from agentreplay.adapters.openai_compat import LLM
from agentreplay.runtime import ToolError

SYSTEM = ("You summarize risk flags from filings. First list the filings, then read each one, "
          "one tool call at a time. Then answer with short bullet points citing filing IDs.")

FILINGS = {
    "ACME-10K": "Annual report: one customer is 46% of revenue. Auditor notes a material weakness.",
    "ACME-8K": "Current report: CFO resigned effective immediately. Credit covenant waiver obtained.",
}

def list_filings(ticker):
    return {"filings": [k for k in FILINGS if k.startswith(ticker.upper() + "-")]}

def read_filing(filing_id):
    return {"filing_id": filing_id, "text": FILINGS[filing_id]}

TOOLS = {"list_filings": list_filings, "read_filing": read_filing}

def _spec(name, arg):
    return {"name": name, "description": name.replace("_", " "), "parameters": {
        "type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}}

SPECS = [_spec("list_filings", "ticker"), _spec("read_filing", "filing_id")]

def _model():
    name = os.environ.get("AGENTREPLAY_MODEL")
    if not name:
        raise RuntimeError("set AGENTREPLAY_MODEL to the exact model ID")
    return name

def run(ctx, ticker):
    model = ctx.effect("model", _model)  # recorded, so replay needs no env vars
    today = ctx.effect("today", lambda: date.today().isoformat())
    messages = [{"role": "user", "content": f"Risk brief for {ticker}. Today is {today}."}]
    for _ in range(8):
        reply = ctx.llm(model, SYSTEM, messages, SPECS)
        calls = reply.get("tool_calls") or ([reply["tool_call"]] if reply["tool_call"] else [])
        if not calls:
            return reply["text"]
        messages.append({"role": "assistant", "tool_calls": calls} if len(calls) > 1
                        else {"role": "assistant", "tool_call": calls[0]})
        for call in calls:  # one at a time, in the model's order, so replay is deterministic
            try:
                result = ctx.tool(call["name"], call["args"])
            except ToolError as e:
                result = {"error": str(e)}
            messages.append({"role": "tool", "name": call["name"], "content": result})
    raise RuntimeError("no answer after 8 model calls")
