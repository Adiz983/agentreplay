import json
from . import wire

FIELDS = ("type", "name", "model", "input", "output", "input_tokens", "output_tokens", "reasoning_tokens",
          "latency_ms")

def read_json(path):
    """One JSON document, or one per line."""
    with open(path, encoding="utf-8-sig") as f:
        text = f.read()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = []
        for n, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{n}: invalid JSON ({e.msg})") from None
    return data

def load_log(path):
    data = read_json(path)
    rows = data if isinstance(data, list) else [data]
    if not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"{path}: expected one or more JSON objects")
    return rows

def _get(obj, path):
    """Dotted lookup that also finds keys containing dots, as OpenTelemetry attributes do."""
    if not isinstance(obj, dict):
        return None
    if path in obj:
        return obj[path]
    parts = path.split(".")
    for i in range(len(parts) - 1, 0, -1):
        head = ".".join(parts[:i])
        if head in obj:
            return _get(obj[head], ".".join(parts[i:]))
    return None

def mcp_calls(source):
    """Pair JSON-RPC `tools/call` requests with responses, batched or not, in request order."""
    def flat(x):
        return [m for item in x for m in flat(item)] if isinstance(x, list) else [x]
    calls, waiting = [], {}
    for n, msg in enumerate(flat(read_json(source)), 1):
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            raise ValueError(f"{source}: message {n} is not JSON-RPC 2.0")
        key = json.dumps(msg.get("id"))
        if msg.get("method") == "tools/call":
            params = msg.get("params")
            if not isinstance(params, dict) or not isinstance(params.get("name"), str) or "id" not in msg:
                raise ValueError(f"{source}: message {n}: tools/call needs an id and params.name")
            call = {"name": params["name"], "args": wire._args(params.get("arguments") or {}),
                    "response": {"ok": False, "error": "no response captured"}}
            calls.append(call)
            waiting.setdefault(key, []).append(call)
        elif "method" not in msg and waiting.get(key):
            result, error = msg.get("result"), msg.get("error")
            if error is not None:
                response = {"ok": False, "error": json.dumps(error, sort_keys=True)}
            elif isinstance(result, dict) and result.get("isError"):
                response = {"ok": False, "error": wire._text(result.get("content")) or "tool error"}
            else:
                response = {"ok": True, "value": result}
            waiting[key].pop(0)["response"] = response
    if not calls:
        raise ValueError(f"{source}: no tools/call requests found")
    return calls

def import_log(source, out, fmt, mapping=(), redact=True, patterns=()):
    if fmt == "mcp":
        if mapping:
            raise ValueError("--map needs --format jsonl-map")
        calls = mcp_calls(source)
        b = wire.Builder(out, redact, patterns, "import", fmt)
        for c in calls:
            b.step("tool", c["name"], {"args": c["args"]}, c["response"], None)
        b.finish()
        return b.seq
    rows = load_log(source)
    paths = {k: k for k in FIELDS}
    for item in mapping:
        key, sep, path = item.partition("=")
        if fmt != "jsonl-map" or not sep or key not in FIELDS:
            raise ValueError(f"--map needs --format jsonl-map and field=path, field one of {', '.join(FIELDS)}")
        paths[key] = path
    items = []
    for n, row in enumerate(rows, 1):
        try:
            if fmt == "jsonl-map":
                v = {k: _get(row, p) for k, p in paths.items()}
                if v["type"] == "llm":
                    usage = {"prompt_tokens": v["input_tokens"], "completion_tokens": v["output_tokens"],
                             "completion_tokens_details": {"reasoning_tokens": v["reasoning_tokens"]}}
                    req = {"model": v["model"], "messages": v["input"] if isinstance(v["input"], list)
                           else [{"role": "user", "content": v["input"]}]}
                    res = {"choices": [{"message": {"content": v["output"]}}], "usage": usage}
                    items.append(("llm", wire.parse("openai", req, res, v["latency_ms"])))
                elif v["type"] == "tool":
                    if not isinstance(v["name"], str):
                        raise ValueError("tool event needs a name")
                    items.append(("tool", (v["name"], wire._args(v["input"] or {}), v["output"], v["latency_ms"])))
            else:
                if not isinstance(row.get("request"), dict) or not isinstance(row.get("response"), dict):
                    raise ValueError('each entry needs {"request": {...}, "response": {...}}')
                items.append(("llm", wire.parse(fmt, row["request"], row["response"], row.get("latency_ms"))))
        except ValueError as e:
            raise ValueError(f"{source}: entry {n}: {e}") from None
    if not items:
        raise ValueError(f"{source}: no llm or tool events found (check --map type=...)")
    b = wire.Builder(out, redact, patterns, "import", fmt)
    for kind, item in items:
        if kind == "llm":
            b.add(item)
        else:
            name, args, value, latency = item
            b.step("tool", name, {"args": args}, {"ok": True, "value": value}, latency)
    b.finish()
    return b.seq
