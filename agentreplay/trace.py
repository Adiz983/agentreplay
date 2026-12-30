import hashlib, json, uuid
from datetime import datetime, timezone
from .files import AtomicFile
from .schema import VERSION as SCHEMA, SchemaError, validate

# USD per 1M tokens: (input, cached input, output). OpenAI standard-tier list prices,
# checked 2026-12-22 against third-party price listings; verify on OpenAI's pricing page.
PRICES = {
    "gpt-4o-mini": (0.15, 0.075, 0.60),  # reported API shutdown: 2027-01-14
    "gpt-4o": (2.50, 1.25, 10.00),
    "demo-large": (3.0, None, 15.0),  # fake
    "demo-small": (0.5, None, 2.0),   # fake
    # Local model you want counted as free? Add its exact ID: "my-model": (0.0, 0.0, 0.0),
}

def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)  # NaN != NaN would show as a false divergence

def digest(kind, name, request):
    return hashlib.sha256(canon([kind, name, request]).encode()).hexdigest()[:16]

def cost(model, usage):
    if model not in PRICES or not usage:
        return None  # unknown is not zero
    i, c, o = PRICES[model]
    if usage.get("cache_write_tokens"):
        return None  # cache writes are billed differently and have no rate here
    cached = usage.get("cached_input_tokens", 0)
    if cached and c is None:
        return None
    return ((usage["input_tokens"] - cached) * i + cached * (c or 0) + usage["output_tokens"] * o) / 1e6

def load_prices(path):
    """JSON: {"model": [input, cached_input_or_null, output]} in USD per 1M tokens."""
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    number = lambda v: type(v) in (int, float) and v >= 0
    if not isinstance(data, dict) or not all(
            isinstance(v, list) and len(v) == 3 and number(v[0]) and number(v[2])
            and (v[1] is None or number(v[1])) for v in data.values()):
        raise ValueError('prices must look like {"model": [input, cached_or_null, output]}')
    PRICES.update({k: tuple(v) for k, v in data.items()})

def now():
    return datetime.now(timezone.utc).isoformat()

class Writer:
    def __init__(self, path, redactor=None, **header):
        self.redactor = redactor
        self.f = AtomicFile(path)  # published on close(); never overwrites
        self.emit({"type": "run", "schema": SCHEMA, "schema_version": SCHEMA,
                   "run_id": uuid.uuid4().hex, "ts": now(), **header})

    def emit(self, row):
        if self.redactor:  # the single point where anything reaches disk
            row = self.redactor.row(row)
        self.f.write(canon(row) + "\n")

def load(path):
    with open(path, encoding="utf-8-sig") as f:
        lines = [(n, line) for n, line in enumerate(f, 1) if line.strip()]
    if len(lines) > 1 and not lines[-1][1].endswith("\n"):  # crashed mid-write
        lines.pop()
    rows = []
    for n, line in lines:
        try:
            rows.append((n, json.loads(line)))
        except json.JSONDecodeError as e:
            raise SchemaError(f"{path}:{n}: invalid JSON ({e.msg})") from None
    validate(rows, path)
    rows = [r for _, r in rows]
    end = rows[-1] if rows[-1]["type"] == "end" else {"status": "truncated"}
    return rows[0], [r for r in rows if r["type"] == "step"], end
