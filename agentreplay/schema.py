"""Trace schema, version 1."""
VERSION = 1
NUM = (int, float)

class SchemaError(ValueError):
    pass

# field: (allowed types, required)
STEP = {"seq": (int, True), "kind": (str, True), "name": (str, True), "request": (dict, True),
        "request_hash": (str, True), "response": (dict, True), "source": (str, True),
        "usage": ((dict, type(None)), False), "cost_usd": ((*NUM, type(None)), False),
        "latency_ms": ((*NUM, type(None)), False), "ts": (str, False)}
CHOICES = {"kind": ("llm", "tool", "effect"), "source": ("live", "recorded", "override", "stub")}

def _fields(row, spec, fail):
    for key, (types, required) in spec.items():
        if key not in row:
            if required:
                fail(f"missing field '{key}'")
        elif not isinstance(row[key], types) or isinstance(row[key], bool):
            fail(f"field '{key}' has wrong type {type(row[key]).__name__}")
        elif key in CHOICES and row[key] not in CHOICES[key]:
            fail(f"field '{key}' must be one of {', '.join(CHOICES[key])}")

def validate(rows, path="trace"):
    """rows: [(line_number, object)]. Raises SchemaError on the first problem."""
    if not rows:
        raise SchemaError(f"{path}: empty trace")
    seq = 0
    for i, (line, row) in enumerate(rows):
        def fail(message):
            raise SchemaError(f"{path}:{line}: {message}")
        if not isinstance(row, dict):
            fail("line is not a JSON object")
        kind = row.get("type")
        if i == 0:
            if kind != "run":
                fail("first line must have type 'run'")
            version = row.get("schema_version", row.get("schema"))  # v0.1.0 wrote 'schema'
            if version != VERSION:
                fail(f"unsupported schema_version {version!r} (this tool reads {VERSION})")
        elif kind == "step":
            _fields(row, STEP, fail)
            seq += 1
            if row["seq"] != seq:
                fail(f"expected seq {seq}, got {row['seq']}")
            response = row["response"]
            if not isinstance(response.get("ok"), bool) or ("value" if response.get("ok") else "error") not in response:
                fail("response needs boolean 'ok' plus 'value' (ok) or 'error' (not ok)")
            usage = row.get("usage")
            if usage is not None and not all(type(usage.get(k)) is int and usage[k] >= 0
                                             for k in ("input_tokens", "output_tokens")):
                fail("usage needs non-negative integer input_tokens and output_tokens")
            if usage is not None and "reasoning_tokens" in usage and not (
                    type(usage["reasoning_tokens"]) is int and usage["reasoning_tokens"] >= 0):
                fail("usage.reasoning_tokens must be a non-negative integer")
        elif kind == "end":
            if not isinstance(row.get("status"), str):
                fail("end line needs a string 'status'")
            if i != len(rows) - 1:
                fail("'end' must be the last line")
        else:
            fail(f"unknown line type {kind!r}")
