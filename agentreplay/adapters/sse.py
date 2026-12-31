"""Rebuild a normal (non-streaming) response object from a finished SSE stream.

Raises ValueError for anything incomplete or unreadable: a partial reply is never recorded as a good one.
Messages deliberately don't quote the payload."""
import json

def events(data):
    """-> [(event name or None, data string)]"""
    out, name, lines = [], None, []
    for line in data.decode("utf-8").replace("\r\n", "\n").split("\n") + [""]:
        if not line:
            if lines:
                out.append((name, "\n".join(lines)))
            name, lines = None, []
        elif not line.startswith(":"):
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "data":
                lines.append(value)
            elif field == "event":
                name = value
    return out

def _chat(items):
    text, calls, usage, finish, done = [], {}, None, None, False
    for _, raw in items:
        if raw == "[DONE]":
            done = True
            continue
        chunk = json.loads(raw)
        if chunk.get("error"):
            raise ValueError("the stream reported an error")
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            if choice.get("index", 0) != 0:
                raise ValueError("more than one choice (n > 1) is not supported")
            delta = choice.get("delta") or {}
            text.append(delta.get("content") or "")
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(part.get("index", 0), {"id": None, "name": "", "arguments": ""})
                fn = part.get("function") or {}
                call["id"] = part.get("id") or call["id"]
                call["name"] = call["name"] or fn.get("name") or ""
                call["arguments"] += fn.get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    if not (done and finish):
        raise ValueError("stream ended before finish_reason and [DONE]")
    if not all(c["name"] for c in calls.values()):
        raise ValueError("a tool call arrived without a name")
    message = {"content": "".join(text), "tool_calls": [
        {"id": c["id"] or f"stream_{i}", "function": {"name": c["name"], "arguments": c["arguments"]}}
        for i, c in sorted(calls.items())]}
    return {"choices": [{"message": message}], "usage": usage}

def _responses(items):
    for _, raw in items:
        if raw == "[DONE]":
            continue
        event = json.loads(raw)
        if event.get("type") == "response.completed":
            return event["response"]
        if event.get("type") in ("response.failed", "response.incomplete", "error"):
            raise ValueError(f"the stream ended with {event['type']}")
    raise ValueError("stream ended before response.completed")

def _anthropic(items):
    blocks, usage, model, stopped = {}, {}, None, False
    for _, raw in items:
        e = json.loads(raw)
        kind = e.get("type")
        if kind == "error":
            raise ValueError("the stream reported an error")
        if kind == "message_start":
            model = e["message"].get("model")
            usage.update(e["message"].get("usage") or {})
        elif kind == "content_block_start":
            blocks[e["index"]] = dict(e["content_block"], _json="")
        elif kind == "content_block_delta":
            block, delta = blocks[e["index"]], e["delta"]
            if delta["type"] == "text_delta":
                block["text"] = block.get("text", "") + delta["text"]
            elif delta["type"] == "input_json_delta":
                block["_json"] += delta["partial_json"]
        elif kind == "message_delta":
            usage.update({k: v for k, v in (e.get("usage") or {}).items() if v is not None})
        elif kind == "message_stop":
            stopped = True
    if not stopped:
        raise ValueError("stream ended before message_stop")
    content = []
    for _, block in sorted(blocks.items()):
        partial = block.pop("_json")
        if block.get("type") == "tool_use" and partial:
            block["input"] = json.loads(partial)
        content.append(block)
    return {"model": model, "content": content, "usage": usage}

def assemble(path, data):
    build = _anthropic if path.endswith("/messages") else _responses if path.endswith("/responses") else _chat
    try:
        return build(events(data))
    except (KeyError, TypeError, AttributeError, IndexError) as e:
        raise ValueError(f"unexpected event shape ({type(e).__name__})") from None
    except json.JSONDecodeError:
        raise ValueError("an event is not valid JSON") from None
    except UnicodeDecodeError:
        raise ValueError("the stream is not valid UTF-8") from None
