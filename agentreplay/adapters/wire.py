"""Turn OpenAI / Anthropic wire exchanges into trace steps, and replay them.

A wire trace has no agent code. `run` re-issues the recorded requests, so replay checks and re-serves
the log; it cannot show how your agent would react to a changed step."""
import json
from .. import trace as T
from ..redact import Redactor
from ..runtime import ToolError

AGENT = "agentreplay.adapters.wire:run"
TOOLS = {}

def LLM(request):
    raise RuntimeError("wire traces cannot be re-recorded with `record MODULE:run`")

def run(ctx, _):
    text = None
    for s in list(getattr(ctx, "recorded", [])):
        r = s["request"]
        try:
            if s["kind"] == "llm":
                text = ctx.llm(r["model"], r.get("system"), r.get("messages"), r.get("tools"))["text"]
            elif s["kind"] == "tool":
                ctx.tool(s["name"], r["args"])
        except ToolError:
            pass  # the recorded failure is already in the step
    return text

def _text(content):
    if isinstance(content, str):
        return content
    return "".join(b.get("text") or "" for b in content or [] if isinstance(b, dict))

def _args(raw):
    if isinstance(raw, str):
        try:
            raw = json.loads(raw or "{}")
        except json.JSONDecodeError:
            return {"_raw": raw}
    return raw if isinstance(raw, dict) else {"_raw": raw}

def _call(i, name, args):
    return {"id": i, "name": name, "args": _args(args)}

def _turn_calls(messages):
    """-> ({id: (name, args)} of the last assistant turn, index where that turn ends)"""
    calls, end = {}, 0
    for n, m in enumerate(messages):
        found = [(c.get("id"), c["function"]["name"], c["function"].get("arguments"))
                 for c in m.get("tool_calls") or []]
        if m.get("type") == "function_call":
            found = [(m.get("call_id"), m.get("name"), m.get("arguments"))]
        if m.get("role") == "assistant" and isinstance(m.get("content"), list):
            found += [(b.get("id"), b.get("name"), b.get("input")) for b in m["content"]
                      if isinstance(b, dict) and b.get("type") == "tool_use"]
        if m.get("role") == "assistant" or m.get("type") == "function_call":
            if end != n:  # a new turn (consecutive function_call items are one turn)
                calls = {}
            calls.update({i: (name, _args(args)) for i, name, args in found})
            end = n + 1
    return calls, end

def request_parts(fmt, req):
    """-> (model, system, messages, tools, tool_results{id: (ok, value)})"""
    results, system = {}, req.get("system") or req.get("instructions")
    messages = req.get("messages", req.get("input"))
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if not isinstance(messages, list):
        raise ValueError("request needs a 'messages' list (or 'input' for the Responses API)")
    rest, systems = [], []
    for m in messages:
        if m.get("role") in ("system", "developer"):
            systems.append(_text(m.get("content")))
            continue
        rest.append(m)
        if m.get("role") == "tool":
            results[m.get("tool_call_id")] = (True, m.get("content"))
        if m.get("type") == "function_call_output":
            results[m.get("call_id")] = (True, m.get("output"))
        for b in m.get("content") if isinstance(m.get("content"), list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                results[b.get("tool_use_id")] = (not b.get("is_error"), b.get("content"))
    if system is not None:
        systems.insert(0, _text(system))
    calls, end = _turn_calls(rest)
    fresh = {}  # results answering the last turn -> the call they answer, for clients that rename IDs
    for m in rest[end:]:
        blocks = m.get("content") if isinstance(m.get("content"), list) else []
        for i in [m.get("tool_call_id"), m.get("call_id"),
                  *(b.get("tool_use_id") for b in blocks if isinstance(b, dict))]:
            if i in calls:
                fresh[i] = calls[i]
    results = {i: (*v, fresh.get(i)) for i, v in results.items()}
    return req.get("model"), "\n".join(systems) or None, rest, req.get("tools"), results

def reasoning_count(u, details, key="reasoning_tokens"):
    """The provider's own count, or None. Never estimated from thinking text."""
    n = (u.get(details) or {}).get(key)
    return n if type(n) is int and n >= 0 else None

def response_parts(fmt, res):
    """-> (text, [calls], usage or None)"""
    u, calls = res.get("usage") or {}, []
    cached = write = 0
    reasoning, hidden = None, False
    if fmt == "anthropic":
        blocks = res["content"]
        text = _text([b for b in blocks if b.get("type") == "text"])
        calls = [_call(b["id"], b["name"], b.get("input")) for b in blocks if b.get("type") == "tool_use"]
        cached, write = u.get("cache_read_input_tokens") or 0, u.get("cache_creation_input_tokens") or 0
        tin, tout = u.get("input_tokens"), u.get("output_tokens")
        tin = None if tin is None else tin + cached + write  # Anthropic reports cache tokens separately
        reasoning = reasoning_count(u, "output_tokens_details", "thinking_tokens")  # part of output_tokens
        hidden = reasoning is None and any(b.get("type") in ("thinking", "redacted_thinking") for b in blocks)
    elif "choices" in res:
        m = res["choices"][0]["message"]
        text = _text(m.get("content"))
        calls = [_call(c["id"], c["function"]["name"], c["function"].get("arguments"))
                 for c in m.get("tool_calls") or []]
        tin, tout = u.get("prompt_tokens"), u.get("completion_tokens")
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        reasoning = reasoning_count(u, "completion_tokens_details")
    else:  # Responses API
        items = res["output"]
        text = "".join(_text(i.get("content")) for i in items if i.get("type") == "message")
        calls = [_call(i["call_id"], i["name"], i.get("arguments")) for i in items if i.get("type") == "function_call"]
        tin, tout = u.get("input_tokens"), u.get("output_tokens")
        cached = (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
        reasoning = reasoning_count(u, "output_tokens_details")
    usage = None
    if isinstance(tin, int) and isinstance(tout, int):
        usage = {"input_tokens": tin, "output_tokens": tout}
        if cached:
            usage["cached_input_tokens"] = cached
        if write:
            usage["cache_write_tokens"] = write
        if reasoning is not None:  # absent means "not reported", which is not the same as 0
            usage["reasoning_tokens"] = reasoning
        if hidden:
            usage["reasoning_unreported"] = True
    return text, calls, usage

def parse(fmt, request, response=None, latency_ms=None, error=None):
    """Validate one exchange completely before anything is written."""
    try:
        parts = request_parts(fmt, request)
        out = None if error else response_parts(fmt, response)
    except (KeyError, TypeError, AttributeError, IndexError) as e:
        raise ValueError(f"not a {fmt} request/response pair ({type(e).__name__}: {e})") from None
    model = parts[0] or (response or {}).get("model")
    if not isinstance(model, str):
        raise ValueError("no model name in request or response")
    if latency_ms is not None and type(latency_ms) not in (int, float):
        raise ValueError("latency_ms must be a number")
    return (model, *parts[1:]), out, latency_ms, error

class Builder:
    def __init__(self, path, redact=True, patterns=(), mode="import", source_format="", secrets=()):
        redactor = Redactor(patterns) if redact or patterns else None
        if redactor:
            redactor.known.update(s for s in secrets if len(s) >= 8)
        self.w = T.Writer(path, redactor, agent=AGENT, input=source_format, mode=mode)
        self.seq, self.pending, self.text, self.failed = 0, {}, None, False

    def step(self, kind, name, request, response, latency, usage=None, cost=0.0):
        self.seq += 1
        self.w.emit({"type": "step", "seq": self.seq, "kind": kind, "name": name, "ts": T.now(),
                     "request": request, "request_hash": T.digest(kind, name, request), "response": response,
                     "latency_ms": latency, "usage": usage, "cost_usd": cost, "source": "live"})

    def add(self, parsed):
        (model, system, messages, tools, results), out, latency, error = parsed
        for i, (ok, value, call) in results.items():
            if i not in self.pending and call:  # the client renamed the provider's ID
                i = next((k for k, v in self.pending.items() if v == call), i)
            if i in self.pending:  # tool results arrive in the request after the call
                name, args = self.pending.pop(i)
                self.step("tool", name, {"args": args},
                          {"ok": True, "value": value} if ok else {"ok": False, "error": _text(value) or "tool error"},
                          None)
        request = {"model": model, "system": system, "messages": messages}
        if tools:
            request["tools"] = tools
        self.failed = bool(error)
        if error:
            return self.step("llm", "llm", request, {"ok": False, "error": error}, latency, cost=None)
        text, calls, usage = out
        for c in calls:
            self.pending[c["id"]] = (c["name"], c["args"])
        plain = [{"name": c["name"], "args": c["args"]} for c in calls]
        value = {"text": text, "tool_call": plain[0] if plain else None, "usage": usage}
        if len(plain) > 1:
            value["tool_calls"] = plain
        self.text = text
        self.step("llm", "llm", request, {"ok": True, "value": value}, latency, usage, T.cost(model, usage))

    def finish(self):
        for name, args in self.pending.values():  # requested, but the log never shows a result
            self.step("tool", name, {"args": args}, {"ok": False, "error": "no result captured"}, None)
        self.w.emit({"type": "end", "status": "error" if self.failed or not self.seq else "ok",
                     "output": self.text, "error": None if self.seq else "no model calls captured"})
        self.w.f.close()
