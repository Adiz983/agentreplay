"""Non-streaming /chat/completions adapter (OpenAI, LM Studio). Stdlib only.

Env, read at call time: AGENTREPLAY_BASE_URL (default: local LM Studio),
AGENTREPLAY_API_KEY, or OPENAI_API_KEY (sent to api.openai.com only).
"""
import json, os, urllib.error, urllib.parse, urllib.request

def _messages(request):
    out, n, waiting = [{"role": "system", "content": request["system"]}], 0, []
    for m in request["messages"]:
        calls = m.get("tool_calls") or ([m["tool_call"]] if m.get("tool_call") else [])
        if calls:
            sent = []
            for call in calls:
                n += 1  # positional IDs keep random provider IDs out of the trace
                waiting.append(f"call_{n}")
                sent.append({"id": f"call_{n}", "type": "function",
                             "function": {"name": call["name"], "arguments": json.dumps(call["args"])}})
            out.append({"role": "assistant", "content": None, "tool_calls": sent})
        elif m["role"] == "tool":  # results follow in the order the calls were made
            out.append({"role": "tool", "tool_call_id": waiting.pop(0), "content": json.dumps(m["content"])})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out

def _usage(u):
    if not u or "prompt_tokens" not in u or "completion_tokens" not in u:
        return None  # cost becomes null
    usage = {"input_tokens": u["prompt_tokens"], "output_tokens": u["completion_tokens"]}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached:
        usage["cached_input_tokens"] = cached  # already included in input_tokens
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if type(reasoning) is int and reasoning >= 0:
        usage["reasoning_tokens"] = reasoning  # already included in output_tokens
    return usage

def LLM(request):
    base = os.environ.get("AGENTREPLAY_BASE_URL", "http://localhost:1234/v1").rstrip("/")
    key = os.environ.get("AGENTREPLAY_API_KEY")
    if not key and urllib.parse.urlsplit(base).hostname == "api.openai.com":
        key = os.environ.get("OPENAI_API_KEY")
    body = {"model": request["model"], "messages": _messages(request), "stream": False}
    if request.get("tools"):
        body["tools"] = [{"type": "function", "function": t} for t in request["tools"]]
        body["parallel_tool_calls"] = False
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None
    message = data["choices"][0]["message"]
    calls = [{"name": c["function"]["name"], "args": json.loads(c["function"]["arguments"] or "{}")}
             for c in message.get("tool_calls") or []]
    if not calls and not (message.get("content") or "").strip():
        thinking = message.get("reasoning_content") or message.get("reasoning") or ""
        raise RuntimeError(f"empty reply, finish_reason={data['choices'][0].get('finish_reason')}, "
                           f"reasoning tail: {thinking[-500:]!r}")
    reply = {"text": message.get("content") or "", "tool_call": calls[0] if calls else None,
             "usage": _usage(data.get("usage"))}
    if len(calls) > 1:  # single-call replies keep their old shape, so old traces are unchanged
        reply["tool_calls"] = calls
    return reply
