"""Best-effort secret redaction. Catches known formats and secret-named fields, not every secret."""
import os, re, tempfile
from collections import Counter
from . import trace as T
from .files import AtomicFile, lock

BUILTIN = [
    ("BEARER", r"(?i)(\bbearer\s+)(?=[\w.~+/=-]*\d|[\w.~+/=-]{20,})[\w.~+/=-]{8,}"),
    ("ANTHROPIC_KEY", r"\bsk-ant-[\w-]{8,}"),
    ("OPENAI_KEY", r"\bsk-[\w-]{16,}"),
    ("GITHUB_TOKEN", r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,})"),
    ("AWS_KEY", r"\bAKIA[0-9A-Z]{16}"),
]
SENSITIVE = ("api_key", "apikey", "api-key", "authorization", "token", "secret", "password", "credential")
DONE = re.compile(r"(?i)(bearer )?\[REDACTED:[A-Z_]+\]")
PLACEHOLDER = re.compile(r"(\[REDACTED:[A-Z_]+\])")

class Redactor:
    def __init__(self, patterns=()):
        try:
            custom = [("CUSTOM", re.compile(p)) for p in patterns]
        except re.error as e:
            raise ValueError(f"bad --pattern: {e}")
        self.rules = custom + [(tag, re.compile(p)) for tag, p in BUILTIN]
        self.counts, self.known = Counter(), set()

    def text(self, s):
        for value in sorted(self.known, key=len, reverse=True):  # a secret field's value reused elsewhere
            if value in s:
                self.counts["SECRET_FIELD"] += s.count(value)
                s = s.replace(value, "[REDACTED:SECRET_FIELD]")
        for tag, rx in self.rules:
            keep = r"\g<1>" if tag == "BEARER" else ""
            parts = PLACEHOLDER.split(s)  # never rewrite a placeholder, so redaction is idempotent
            for i in range(0, len(parts), 2):
                parts[i], n = rx.subn(lambda m: m.expand(keep) + f"[REDACTED:{tag}]", parts[i])
                if n:
                    self.counts[tag] += n
            s = "".join(parts)
        return s

    def scrub(self, obj, secret=False):
        """secret: False, "str" (redact strings) or "all" (numbers too)."""
        if isinstance(obj, str):
            if not secret:
                return self.text(obj)
            if not obj or DONE.fullmatch(obj):
                return obj
            if len(obj) >= 8:
                self.known.add(obj)
            self.counts["SECRET_FIELD"] += 1
            return "[REDACTED:SECRET_FIELD]"
        if secret == "all" and type(obj) in (int, float):
            self.counts["SECRET_FIELD"] += 1
            return "[REDACTED:SECRET_FIELD]"
        if isinstance(obj, list):
            return [self.scrub(v, secret) for v in obj]
        if isinstance(obj, dict):
            if obj.get("type") in ("object", "string", "array", "integer", "number", "boolean"):
                secret = False  # a tool's JSON schema, not a secret value
            out = {}
            for k, v in obj.items():
                flag = secret
                if any(w in k.lower() for w in SENSITIVE):  # "...tokens" are counts, so keep numbers
                    flag = secret or ("str" if k.lower().endswith("tokens") else "all")
                out[self.text(k)] = self.scrub(v, flag)
            return out
        return obj

    def row(self, row):
        counts = self.counts.copy()
        self.scrub(row)  # learn secret fields first: a copy can sit earlier in the same row
        self.counts = counts
        row = self.scrub(row)
        if row.get("type") == "run":
            row["redacted"] = True
        if row.get("type") == "step":
            row["request_hash"] = T.digest(row["kind"], row["name"], row["request"])
        return row

    def summary(self):
        found = ", ".join(f"{k}={n}" for k, n in sorted(self.counts.items()))
        return f"redacted: {found or 'nothing'}"

def redact_file(source, out=None, in_place=False, patterns=()):
    """Returns (jsonl_text, redactor); writes to `out` or over `source` if asked."""
    if in_place:
        with lock(os.path.abspath(source)):
            text, r = _redact(source, patterns)
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(source)), suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)
                os.replace(tmp, source)  # atomic
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        return text, r
    text, r = _redact(source, patterns)
    if out:
        f = AtomicFile(out)
        f.write(text)
        f.close()
    return text, r

def _redact(source, patterns):
    header, steps, end = T.load(source)
    rows = [header, *steps] + ([end] if end.get("type") == "end" else [])
    r = Redactor(patterns)
    for row in rows:
        r.scrub(row)  # first pass learns secret values, so earlier copies are caught too
    r.counts.clear()
    return "".join(T.canon(r.row(row)) + "\n" for row in rows), r
