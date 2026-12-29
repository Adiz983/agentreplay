import argparse, json, os, sys
from . import __version__, gate, runtime, trace as T
from .redact import redact_file
from .diff import diff, render
from .policy import check, load_policy

def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # model text vs. Windows encodings
    p = argparse.ArgumentParser(prog="agentreplay")
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record"); r.add_argument("agent"); r.add_argument("--input", required=True); r.add_argument("-o", required=True)
    r = sub.add_parser("replay"); r.add_argument("trace"); r.add_argument("--overrides"); r.add_argument("-o", required=True)
    r = sub.add_parser("show"); r.add_argument("trace")
    r = sub.add_parser("diff"); r.add_argument("baseline"); r.add_argument("candidate"); r.add_argument("--json", action="store_true")
    rec, rep, dif = (sub.choices[n] for n in ("record", "replay", "diff"))
    rec.add_argument("--redact", action="store_true")
    for cmd in (rec, rep):
        cmd.add_argument("--pattern", action="append", default=[])
    r = sub.add_parser("redact"); r.add_argument("trace"); r.add_argument("--pattern", action="append", default=[])
    where = r.add_mutually_exclusive_group(); where.add_argument("-o"); where.add_argument("--in-place", action="store_true")
    dif.add_argument("--fail-on", action="append", default=[], help="drift,loop,tokens,status")
    dif.add_argument("--max-loop", type=int)
    dif.add_argument("--max-token-delta", type=float, help="percent")
    dif.add_argument("--allow-stubbed-fail", action="store_true", help="count stubbed estimates in gates")
    dif.add_argument("--policy", help="JSON file of invariants checked on the candidate")
    dif.epilog = "exit codes: 0 pass, 1 gate failed (or, without a gate, runs differ), 2 usage, file or schema error"
    sub.add_parser("validate", help="check a trace against the schema").add_argument("trace")
    rep.add_argument("--from-step", type=int, help="earliest step the --overrides may change")
    a = p.parse_args(argv)
    if a.cmd in ("record", "replay") and os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())  # the console script, unlike -m, omits it; agents live there

    if a.cmd in ("show", "validate"):
        try:
            steps, end = T.load(a.trace)[1:]
        except (ValueError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        if a.cmd == "validate":
            print(f"valid: {len(steps)} steps, status {end['status']}")
            return 0
        for s in steps:
            u = s["usage"] or {}
            what = s["request"].get("args", s["request"].get("model", ""))
            print(f"{s['seq']:>3} {s['kind']:6} {s['name']:14} {s['source']:8} "
                  f"tok={u.get('input_tokens', 0) + u.get('output_tokens', 0):<5} {T.canon(what)}")
        return 0
    if a.cmd == "redact":
        try:
            text, redactor = redact_file(a.trace, a.o, a.in_place, a.pattern)
        except (ValueError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        if not (a.o or a.in_place):
            sys.stdout.buffer.write(text.encode("utf-8"))
        print(redactor.summary(), file=sys.stderr)
        return 0
    if a.cmd == "diff":
        checks = {c.strip() for v in a.fail_on for c in v.split(",") if c.strip()}
        if checks - set(gate.CHECKS):
            p.error(f"unknown --fail-on value(s): {sorted(checks - set(gate.CHECKS))}")
        if (a.max_loop is not None and "loop" not in checks) or (
                a.max_token_delta is not None and "tokens" not in checks) or (
                a.allow_stubbed_fail and "tokens" not in checks and not a.policy):
            p.error("a threshold was given without its --fail-on check")
        try:
            d = diff(a.baseline, a.candidate)
            policy = load_policy(a.policy) if a.policy else None
        except (ValueError, OSError, KeyError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2  # not to be confused with a gate failure
        if checks:
            d["gate"] = gate.evaluate(d, checks, a.max_loop, a.max_token_delta or 0.0, a.allow_stubbed_fail)
        if policy:
            _, steps, end = T.load(a.candidate)
            failures, skipped = check(steps, end["status"], policy, a.allow_stubbed_fail)
            g = d.get("gate", {"failures": [], "skipped": []})
            failures = g["failures"] + [f for f in failures if f not in g["failures"]]
            d["gate"] = {"passed": not failures, "failures": failures, "skipped": g["skipped"] + skipped}
        print(json.dumps(d, indent=2) if a.json else render(d))
        if not checks and not policy:
            return 1 if d["first_divergence"] else 0  # same convention as diff(1)
        if not a.json:
            print("\nGATE " + ("PASSED" if d["gate"]["passed"] else "FAILED"))
            for line in d["gate"]["failures"] + d["gate"]["skipped"]:
                print(f"  {line}")
        return 0 if d["gate"]["passed"] else 1
    try:
        if a.cmd == "record":
            status, output, error = runtime.record(a.agent, a.input, a.o, a.redact, a.pattern)
        else:
            overrides = None
            if a.overrides:
                with open(a.overrides, encoding="utf-8-sig") as f:
                    overrides = json.load(f)
            if a.from_step is not None:
                overrides = {**(overrides or {}), "from_step": a.from_step}
            status, output, error = runtime.replay(a.trace, a.o, overrides, a.pattern)
    except (ValueError, OSError) as e:  # bad override file, missing trace, existing output
        status, output, error = "invalid", None, str(e)
    print(f"{status}: {error or output}")
    return 0 if status == "ok" else 2

if __name__ == "__main__":
    sys.exit(main())
