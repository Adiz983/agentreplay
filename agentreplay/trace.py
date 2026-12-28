import hashlib, json, os, uuid
from datetime import datetime, timezone

SCHEMA = 1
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
    cached = usage.get("cached_input_tokens", 0)
    if cached and c is None:
        return None
    return ((usage["input_tokens"] - cached) * i + cached * (c or 0) + usage["output_tokens"] * o) / 1e6

def now():
    return datetime.now(timezone.utc).isoformat()

class Writer:
    def __init__(self, path, redactor=None, **header):
        self.redactor = redactor
        folder = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(folder):  # a fresh clone has no traces/
            os.makedirs(folder, exist_ok=True)
        self.f = open(path, "x", encoding="utf-8", newline="\n")  # never overwrite a trace
        self.emit({"type": "run", "schema": SCHEMA, "run_id": uuid.uuid4().hex, "ts": now(), **header})

    def emit(self, row):
        if self.redactor:  # the single point where anything reaches disk
            row = self.redactor.row(row)
        self.f.write(canon(row) + "\n")
        self.f.flush()  # keep partial traces after a crash

def load(path):
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    if len(lines) > 1 and not lines[-1].endswith("\n"):  # crashed mid-write
        lines.pop()
    rows = [json.loads(line) for line in lines]
    if not rows or rows[0].get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a schema-{SCHEMA} trace")
    end = rows[-1] if rows[-1]["type"] == "end" else {"status": "truncated"}
    return rows[0], [r for r in rows if r["type"] == "step"], end
