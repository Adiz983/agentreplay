# agentreplay

**Record an AI agent run once. Replay it offline, change one step, and see what diverged and what it cost.**

Early prototype. Python, standard library only, JSONL traces.

![CI](https://github.com/Adiz983/agentreplay/actions/workflows/ci.yml/badge.svg)

## 60-Second Quickstart
Python 3.10+. No runtime dependencies, no API key.

    git clone https://github.com/Adiz983/agentreplay.git
    cd agentreplay
    python -m venv .venv

Activate it: `.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS/Linux. Then:

    python -m pip install "setuptools>=70.1"
    python -m pip install --no-build-isolation --no-deps -e .
    agentreplay --version

    python examples/quickstart_agent.py --mode baseline -o traces/qs-base.jsonl
    python examples/quickstart_agent.py --mode regression -o traces/qs-bad.jsonl
    agentreplay redact traces/qs-base.jsonl -o traces/qs-base-clean.jsonl
    agentreplay redact traces/qs-bad.jsonl -o traces/qs-bad-clean.jsonl
    agentreplay replay traces/qs-base-clean.jsonl -o traces/qs-replay.jsonl
    agentreplay replay traces/qs-base-clean.jsonl --from-step 4 --overrides examples/quickstart_override.json -o traces/qs-override.jsonl
    agentreplay diff traces/qs-base-clean.jsonl traces/qs-bad-clean.jsonl --fail-on drift,loop

The last command **should fail with exit code 1**: the regression adds a retry loop.
Outputs are never overwritten, so delete `traces/qs-*` before running again.
Without installing, use `python -m agentreplay` in place of `agentreplay`.

| Command | Purpose | Key options |
|---|---|---|
| `agentreplay record MODULE:run --input TEXT -o FILE` | Run an agent live and capture it | `--redact`, `--pattern` |
| `agentreplay replay TRACE -o FILE` | Re-run offline from the trace | `--overrides FILE`, `--from-step N` (with overrides), `--pattern` |
| `agentreplay redact TRACE` | Scrub secrets (prints to stdout) | `-o FILE`, `--in-place`, `--pattern` |
| `agentreplay diff BASE CANDIDATE` | Compare two runs | `--json`, `--fail-on drift,loop,tokens,status`, `--max-loop`, `--max-token-delta`, `--allow-stubbed-fail` |

Run the tests with `python -m unittest discover -s tests -t . -v`.

## Policy gates
    agentreplay diff BASE CANDIDATE --fail-on drift,loop --policy examples/policy.json
    agentreplay validate TRACE

Policy keys (all optional, checked on the candidate): `max_tool_calls`, `tool_budgets`, `max_tokens` (input + output,
whole run), `max_cost_usd`, `max_latency_ms`, `max_step_latency_ms`, `forbidden_tools`, `forbidden_sequences`
(consecutive tool calls). An unfinished candidate always fails.

Exit codes: **0** pass, **1** gate failed (without a gate: runs differ), **2** usage, file or schema error.
A check that can't be measured because of stubbed or replayed steps prints `NOT CHECKED` and does not fail,
so read the report: replayed traces have no latency.

Traces carry `schema_version: 1` (v0.1.0 traces still load). A trace is written to `FILE.partial` and renamed when
finished, so `FILE` is never half-written; a crash leaves the `.partial`. `FILE.lock` sidecars hold advisory locks,
which only agentreplay processes honor.

## Capture without changing your agent
Point any OpenAI- or Anthropic-compatible client at the recording proxy. Streaming and non-streaming requests both work:

    agentreplay record --proxy --upstream http://localhost:1234 -o traces/run.jsonl

Then set the client's base URL to `http://127.0.0.1:8765/v1` (Anthropic SDKs: `http://127.0.0.1:8765`)
and press Ctrl+C when done. Upstream examples: `http://localhost:11434` (Ollama), `https://api.openai.com`,
`https://api.anthropic.com`. Try it with no model or key: `python examples/smoke_record.py traces/smoke.jsonl`

Or convert logs you already have:

    agentreplay import examples/logs/openai.json --format openai -o traces/openai.jsonl
    agentreplay import examples/logs/anthropic.json --format anthropic -o traces/anthropic.jsonl
    agentreplay import examples/logs/events.ndjson --format jsonl-map -o traces/events.jsonl --map type=kind --map name=tool --map input=in --map output=out --map model=attributes.gen_ai.request.model --map input_tokens=attributes.gen_ai.usage.input_tokens --map output_tokens=attributes.gen_ai.usage.output_tokens

`openai` and `anthropic` take a JSON array or JSON Lines of `{"request": ..., "response": ..., "latency_ms": ...}`.
`jsonl-map` takes flat events (not raw OTLP exports); events whose type is not `llm` or `tool` are skipped.
Imports and the proxy redact by default (`--no-redact-on-write` to disable). Request headers are never stored.
Add rates for unpriced models with `--prices FILE`: `{"model": [input, cached_or_null, output]}` per 1M tokens.

**Streams** (`stream: true`) are passed to the client as they arrive and stored as one ordinary step, so a streamed
and a non-streamed run can be diffed. Replay does not re-emit a stream. A stream that is cut off or unreadable is
recorded as a failed step and the proxy exits `2`; `--reject-streaming` refuses streams with HTTP 400 instead.
Chat Completions streams report token usage only if the client asks; `--stream-usage` asks for it, which changes
the request and adds a usage chunk to what the client receives. Without usage, token and cost gates cannot pass.

**What replay means here:** these traces hold no agent code. Replay re-issues the logged requests to check and
re-serve the log, and overrides do not change later requests. Use `ctx.llm` / `ctx.tool` for what-if replay.
To catch regressions, diff two captured runs.

Batched or single MCP `tools/call` JSON-RPC messages can be imported too (`--format mcp`). This converts a log;
it is not a live MCP proxy. JSON-RPC batching was dropped from MCP in the 2025-06-18 revision, so batches are for older logs.

    agentreplay import examples/logs/mcp.json --format mcp -o traces/mcp.jsonl

Agents handle parallel calls with `reply.get("tool_calls")` (present only when there are two or more).

## Reasoning-token gates
Reasoning tokens are recorded when the provider reports them (OpenAI `reasoning_tokens`, Anthropic
`thinking_tokens`). They are already part of output tokens, so cost is not counted twice. A missing count is
never estimated, and never treated as zero.

    agentreplay import examples/logs/reasoning.json --format openai -o traces/think.jsonl
    agentreplay diff traces/think.jsonl traces/think.jsonl --policy examples/reasoning_policy.json

That should fail: 3560 of 3785 output tokens are reasoning. Policy keys: `max_reasoning_tokens`,
`max_reasoning_ratio` (0 to 1, over calls that report a count). `--fail-on reasoning` fails when the candidate
reasons more than the baseline (`--max-reasoning-delta PCT` allows some variation). Unreported counts print
`NOT CHECKED`; Anthropic thinking without a count fails as unverifiable. Traces recorded before this version
did not keep the count, so re-record them.

## Why
Debugging an agent by re-running it costs money, can repeat real side effects (refunds, emails, writes),
and may not reproduce the bug, because model and tool responses vary. agentreplay records every model call,
tool call and wrapped nondeterministic value, then serves them back without calling anything live.
If a change makes a request the recording can't answer, replay stops and names the step. It never invents a response.

## Demo: finding a retry loop
A sample agent's order lookup times out four times. Replaying with that tool output fixed at step 2
(and two hand-written model stubs) gives this output from `demo.py`.
**The model is fake and the prices are made up**, so the dollar figures only illustrate the report.

    First divergence: step 2  tool:lookup_order -> tool:lookup_order
      response.value.amount: null -> 40
      response.value.error: "upstream_timeout" -> null
      response.value.status: null -> "delivered"

    Step changes (baseline -> candidate):
      - removed 8 (steps 2, 3, 4, 5, 6, 7, 8, 9): tool:lookup_order x4, llm:llm x4
      ~ 11 -> 3  llm:llm  (request.messages)
      ~ 13 -> 5  llm:llm  (request.messages)

    metric                      baseline   candidate       delta
    steps                             13           5          -8
    llm_calls                          7           3          -4
    input_tokens                    1197        ~237       ~-960
    output_tokens                    134         ~51        ~-83
    cost_usd                    0.005601   ~0.001476  ~-0.004125
    max_repeated_tool_call             5           1          -4

    status: ok -> ok
    tool calls: {'lookup_order': 5, 'issue_refund': 1} -> {'lookup_order': 1, 'issue_refund': 1}
    WARNING: candidate: 2 of 3 llm calls are stubbed, so ~ token and cost figures are not measured and their deltas are not savings

`~` marks figures that include stubbed steps.

## A live local-model run
Recorded with `qwen/qwen3.5-9b` on LM Studio, then replayed 10/10 times identically. Changing one filing
returned by a tool at step 8 stops with:

    unresolved: step 9: no recorded response for llm:llm (changed since recording: messages). Add stubs.9 to the overrides.

With a hand-written stub for step 9, the diff was (Day 4 format, final output lines omitted):

    First divergence: step 8  tool:read_filing -> tool:read_filing
      response.value.text: "Current report: CFO resigned effective immediately. Credit covenant waiver obtained." -> "Current report: routine board meeting. No material changes."

    metric                      baseline   candidate       delta
    steps                              9           9          +0
    llm_calls                          4           4          +0
    input_tokens                    1957        1658        -299
    output_tokens                    335         256         -79
    cost_usd                        None        None         n/a
    max_repeated_tool_call             1           1          +0

    status: ok -> ok

**The token deltas here are not savings.** The stubbed step is estimated (characters / 4) while the baseline
was counted by the model server. Since Day 5 the diff marks such figures with `~` and warns.
Both traces are committed (mock data), so you can run `agentreplay diff traces/ticker-20261222-151441.jsonl traces/d4-stub.jsonl`.

## Using it
An agent module exposes `run(ctx, input)`, `LLM(request) -> {text, tool_call, usage}` and `TOOLS`,
and does all I/O through `ctx.llm`, `ctx.tool` or `ctx.effect`.
`agentreplay/adapters/openai_compat.py` works with OpenAI-compatible chat endpoints (tested with LM Studio).

    py -m agentreplay record MODULE:run --input TEXT -o traces/a.jsonl
    py -m agentreplay replay traces/a.jsonl [--overrides FILE] -o traces/b.jsonl
    py -m agentreplay diff traces/a.jsonl traces/b.jsonl [--json]
    py -m agentreplay show traces/a.jsonl
    py -m examples.verify_determinism traces/a.jsonl

Overrides: `from_step`, `model`, `system`, `tool_outputs{step}`, `stubs{step}`.
Steps before `from_step` must match the recording exactly.

## Redaction and CI gate

    py -m agentreplay record MODULE:run --input TEXT -o traces/a.jsonl --redact
    py -m agentreplay redact traces/a.jsonl -o fixtures/a.jsonl [--pattern REGEX]
    py -m agentreplay diff fixtures/a.jsonl traces/b.jsonl --fail-on drift,loop,tokens,status

`diff --fail-on` exits 0 (passed), 1 (failed) or 2 (usage or file error). Options: `--max-loop N`,
`--max-token-delta PCT`, `--allow-stubbed-fail`. The token check is skipped, and says so, when calls are stubbed.
`record --redact` learns a secret field's value only when it first appears, so earlier free-text copies can slip
through; `redact` on a finished trace scans the whole file first. Read a redacted trace before committing it (`*.jsonl` is ignored, so add fixtures with `git add -f`).
If you redacted with `--pattern`, pass the same pattern to `replay`.

## Layout
    agentreplay/   trace.py, runtime.py, diff.py, CLI, adapters/
    examples/      sample agents, override files, determinism checker
    tests/         58 tests

## Current limits
- Sequential calls only. Streaming is captured by the proxy, not by `record MODULE:run`. Several tool calls in one reply are supported and run one at a time, in the model's order.
- **Traces are plain text. Redaction is opt-in and best-effort: it misses unknown secret formats and does not remove personal data.**
- The replay network and side-effect checks are test aids, not a security sandbox.
- Diff alignment is heuristic: repeated identical steps can be paired in more than one way.
- Prices are a hand-maintained table; unknown models report `null`, not zero.

## Roadmap
- [x] Days 1-4: capture, offline replay, live adapter, determinism checks, overrides
- [x] Day 5: flag estimated tokens, align inserted/removed steps, changed arguments, `--json` tests
- [x] Day 6: secret redaction, CI gate, failure-case tests
- [x] Day 7: packaging, quickstart, CI

## License
MIT
