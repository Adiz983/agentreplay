import json
from . import wire

FIELDS = ("type", "name", "model", "input", "output", "input_tokens", "output_tokens", "latency_ms")

def load_log(path):
    """A JSON array, a single object, or one JSON object per line."""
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

def import_log(source, out, fmt, mapping=(), redact=True, patterns=()):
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
                    usage = {"prompt_tokens": v["input_tokens"], "completion_tokens": v["output_tokens"]}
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
