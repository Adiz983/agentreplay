"""All agent I/O goes through Context, so it can be recorded or served from a trace."""
import copy, importlib, json, math, socket, time
from contextlib import contextmanager
from . import trace as T
from .redact import Redactor

class ToolError(Exception): pass
class Halt(BaseException):  # BaseException so agent `except Exception` can't swallow it
    status = "halted"
class Drift(Halt): status = "drift"
class Miss(Halt): status = "unresolved"
class Invalid(Halt): status = "invalid"

def parse_overrides(o):
    """Validate before replaying. `from_step` is exactly where changes may begin."""
    if not isinstance(o, dict):
        raise ValueError("overrides must be a JSON object")
    unknown = set(o) - {"from_step", "model", "system", "tool_outputs", "stubs"}
    if unknown:
        raise ValueError(f"unknown override key(s) {sorted(unknown)}; the system prompt key is 'system'")
    for k in ("model", "system"):
        if k in o and not (isinstance(o[k], str) and o[k].strip()):
            raise ValueError(f"'{k}' must be a non-empty string")
    outputs = {int(k): v for k, v in o.get("tool_outputs", {}).items()}
    stubs = {int(k): v for k, v in o.get("stubs", {}).items()}
    if outputs.keys() & stubs.keys():
        raise ValueError(f"steps {sorted(outputs.keys() & stubs.keys())} are in both tool_outputs and stubs")
    steps = [*outputs, *stubs]
    changes = bool(steps or "model" in o or "system" in o)
    if o and not changes:
        raise ValueError("from_step alone changes nothing")
    if "from_step" in o:
        start = o["from_step"]
        if type(start) is not int or start < 1:
            raise ValueError("from_step must be an integer >= 1")
    else:  # a model or system change with no from_step applies to the whole run
        start = 1 if "model" in o or "system" in o else min(steps, default=math.inf)
    early = sorted(n for n in steps if n < start)
    if early:
        raise ValueError(f"override step(s) {early} come before from_step {start}")
    return start, outputs, stubs

def _llm_stub(seq, value):
    keys = {"text", "tool_call", "tool_calls"}
    if not (isinstance(value, dict) and value.keys() & keys and value.keys() <= keys | {"usage"}):
        raise Invalid(f"step {seq}: an llm stub needs 'text', 'tool_call' and/or 'tool_calls'")
    value = {"text": "", "tool_call": None, **value}
    if "tool_calls" in value:
        calls = value["tool_calls"]
        if not (isinstance(calls, list) and calls and all(
                isinstance(c, dict) and isinstance(c.get("name"), str) and isinstance(c.get("args"), dict)
                for c in calls)):
            raise Invalid(f"step {seq}: 'tool_calls' must be a non-empty list of {{name, args}}")
        if value["tool_call"] not in (None, calls[0]):
            raise Invalid(f"step {seq}: 'tool_call' must equal the first of 'tool_calls'")
        value["tool_call"] = calls[0]
        if len(calls) == 1:
            del value["tool_calls"]
    return value

class Context:
    def __init__(self, writer, llm, tools):
        self.writer, self._llm, self._tools, self.steps = writer, llm, tools, []

    def llm(self, model, system, messages, tools=None):
        request = {"model": model, "system": system, "messages": messages}
        if tools:  # omitted when empty, so Day 1 traces keep their hashes
            request["tools"] = tools
        return self._step("llm", "llm", request)

    def tool(self, name, args):
        return self._step("tool", name, {"args": args})

    def effect(self, name, fn, inputs=None):
        """Wrap clocks, randomness, UUIDs, retrieval: anything nondeterministic."""
        return self._step("effect", name, {} if inputs is None else {"inputs": inputs}, fn)

    def _live(self, kind, name, request, fn):
        try:
            if kind == "llm":
                out = self._llm(copy.deepcopy(request))
            elif kind == "tool":
                out = self._tools[name](**copy.deepcopy(request["args"]))
            else:
                out = fn()
            return {"ok": True, "value": json.loads(T.canon(out))}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def _emit(self, kind, name, request, response, source, latency_ms, recorded=None):
        usage = response["value"].get("usage") if kind == "llm" and response["ok"] else None
        row = {"type": "step", "seq": len(self.steps) + 1, "kind": kind, "name": name, "ts": T.now(),
               "latency_ms": latency_ms, "request": request, "request_hash": T.digest(kind, name, request),
               "response": response, "usage": usage, "source": source,
               "cost_usd": T.cost(request.get("model"), usage) if kind == "llm" else 0.0}
        if recorded:  # later price-table edits must not change a replayed cost
            row["cost_usd"] = recorded["cost_usd"]
        self.steps.append(row)
        self.writer.emit(row)
        if not response["ok"]:
            raise ToolError(response["error"])
        return copy.deepcopy(response["value"])

    def _step(self, kind, name, request, fn=None):
        request = json.loads(T.canon(request))  # snapshot: callers mutate message lists
        start = time.perf_counter()
        response = self._live(kind, name, request, fn)
        ms = round((time.perf_counter() - start) * 1000, 2)
        return self._emit(kind, name, request, response, "live", ms)

class Replay(Context):
    """Never calls live code. Before `start`: strict. From `start` on: recording matched by hash, else stub, else Miss."""
    def __init__(self, writer, recorded, overrides):
        super().__init__(writer, None, None)
        self.recorded, self.used = recorded, set()
        self.start, self.outputs, self.stubs = parse_overrides(overrides)
        self.changes = {k: overrides[k] for k in ("model", "system") if k in overrides}
        self.applied = set()  # override steps and llm changes that actually took effect

    def unused(self):
        left = [f"tool_outputs.{n}" for n in self.outputs if n not in self.applied]
        left += [f"stubs.{n}" for n in self.stubs if n not in self.applied]
        if self.changes and "llm" not in self.applied:
            left += sorted(self.changes)
        return left

    def _why(self, seq, kind, name, request):
        old = self.recorded[seq - 1] if seq <= len(self.recorded) else None
        if not old or (old["kind"], old["name"]) != (kind, name):
            return "the run took a different path from the recording"
        keys = sorted(k for k in request.keys() | old["request"].keys()
                      if (self.writer.redactor.scrub(request) if self.writer.redactor else request).get(k)
                      != old["request"].get(k))
        return f"changed since recording: {', '.join(keys) or 'nothing (already consumed)'}"

    def _step(self, kind, name, request, fn=None):
        seq = len(self.steps) + 1
        if kind == "llm" and seq >= self.start and self.changes:
            request = {**request, **self.changes}
            self.applied.add("llm")
        request = json.loads(T.canon(request))
        redactor = self.writer.redactor  # hash what the trace would store
        h = T.digest(kind, name, redactor.scrub(request) if redactor else request)
        if seq <= self.start:
            # by position; strictly required before `start`
            rec = self.recorded[seq - 1] if seq <= len(self.recorded) else None
            match = rec if rec and rec["request_hash"] == h else None
            if not match and seq < self.start:
                raise Drift(f"step {seq}: {kind}:{name} differs from the recording (code or input changed)")
        else:  # after `start`: any unused recording of the identical request
            match = next((r for r in self.recorded
                          if r["request_hash"] == h and r["seq"] not in self.used), None)
        if seq in self.outputs:
            if kind != "tool" or not match:
                raise Miss(f"step {seq}: tool_outputs.{seq} only replaces a recorded tool call, "
                           f"but this is {kind}:{name}. Use stubs.{seq} instead.")
            response, source = {"ok": True, "value": self.outputs[seq]}, "override"
            self.applied.add(seq)
        elif seq in self.stubs:
            value = self.stubs[seq]
            if kind == "llm":
                value = _llm_stub(seq, value)
                if "usage" not in value:
                    size = lambda x: max(1, len(T.canon(x)) // 4)
                    value["usage"] = {"input_tokens": size(request), "output_tokens": size(value),
                                      "estimated": True}
            response, source = {"ok": True, "value": value}, "stub"
            self.applied.add(seq)
        elif match:
            response, source = match["response"], "recorded"
        else:
            raise Miss(f"step {seq}: no recorded response for {kind}:{name} "
                       f"({self._why(seq, kind, name, request)}). Add stubs.{seq} to the overrides.")
        if match:
            self.used.add(match["seq"])
        return self._emit(kind, name, request, response, source, 0,
                          match if source == "recorded" else None)

@contextmanager
def no_network():
    """Tripwire against accidental calls, not a security sandbox."""
    def blocked(*a, **k):
        raise Halt("network access attempted during replay")
    saved = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo
    socket.socket.connect = socket.socket.connect_ex = socket.getaddrinfo = blocked
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = saved

def execute(ctx, agent_ref, user_input, recorded_end=None):
    module, func = agent_ref.split(":")
    status, output, error = "ok", None, None
    try:
        output = getattr(importlib.import_module(module), func)(ctx, user_input)
    except Halt as e:
        status, error = e.status, str(e)
    except Exception as e:
        status, error = "error", f"{type(e).__name__}: {e}"
    if (status == "ok" and isinstance(ctx, Replay) and ctx.start == math.inf
            and len(ctx.steps) < len(ctx.recorded)):
        status, error = "drift", f"agent stopped after {len(ctx.steps)} of {len(ctx.recorded)} recorded steps"
    if ctx.writer.redactor:
        output, error = ctx.writer.redactor.scrub([output, error])
    # request hashes can't see nondeterminism applied after the last step, so check the output too
    if (status == "ok" and isinstance(ctx, Replay) and ctx.start == math.inf
            and recorded_end and "output" in recorded_end
            and T.canon(output) != T.canon(recorded_end["output"])):
        status, error = "drift", "final output differs from the recording"
    if status == "ok" and isinstance(ctx, Replay) and ctx.start != math.inf:
        if len(ctx.steps) < min(ctx.start - 1, len(ctx.recorded)):
            status, error = "drift", f"agent stopped at step {len(ctx.steps)}, before from_step {ctx.start}"
        elif ctx.unused():
            status, error = "invalid", f"override(s) never applied: {', '.join(ctx.unused())}"
    ctx.writer.emit({"type": "end", "status": status, "output": output, "error": error})
    ctx.writer.f.close()
    return status, output, error

def normalize_ref(ref):
    """Accept path-style references from either OS; traces store the dotted form."""
    module, sep, func = ref.rpartition(":")
    if not (sep and module and func):
        raise ValueError(f"agent must look like module:function, got {ref!r}")
    module = module.replace("\\", "/").removeprefix("./").removesuffix(".py").replace("/", ".")
    return f"{module}:{func}"

def record(agent_ref, user_input, path, redact=False, patterns=()):
    agent_ref = normalize_ref(agent_ref)
    mod = importlib.import_module(agent_ref.split(":")[0])
    redactor = Redactor(patterns) if redact or patterns else None
    writer = T.Writer(path, redactor, agent=agent_ref, input=user_input, mode="record")
    return execute(Context(writer, mod.LLM, mod.TOOLS), agent_ref, user_input)

def replay(source, path, overrides=None, patterns=()):
    header, steps, end = T.load(source)
    if not all(isinstance(header.get(k), str) for k in ("agent", "input", "run_id")):
        raise T.SchemaError(f"{source}: header needs string 'agent', 'input' and 'run_id' to replay")
    overrides = {} if overrides is None else overrides
    parse_overrides(overrides)  # fail before creating the output file
    redactor = Redactor(patterns) if header.get("redacted") or patterns else None
    writer = T.Writer(path, redactor, agent=header["agent"], input=header["input"], mode="replay",
                      parent_run=header["run_id"], overrides=overrides)
    with no_network():
        return execute(Replay(writer, steps, overrides), header["agent"], header["input"], end)
