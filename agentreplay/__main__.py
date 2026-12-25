import argparse, json, sys
from . import runtime, trace as T
from .diff import diff, render

def main():
    sys.stdout.reconfigure(errors="replace")  # model text vs. Windows encodings
    p = argparse.ArgumentParser(prog="agentreplay")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record"); r.add_argument("agent"); r.add_argument("--input", required=True); r.add_argument("-o", required=True)
    r = sub.add_parser("replay"); r.add_argument("trace"); r.add_argument("--overrides"); r.add_argument("-o", required=True)
    r = sub.add_parser("show"); r.add_argument("trace")
    r = sub.add_parser("diff"); r.add_argument("baseline"); r.add_argument("candidate"); r.add_argument("--json", action="store_true")
    a = p.parse_args()

    if a.cmd == "show":
        for s in T.load(a.trace)[1]:
            u = s["usage"] or {}
            what = s["request"].get("args", s["request"].get("model", ""))
            print(f"{s['seq']:>3} {s['kind']:6} {s['name']:14} {s['source']:8} "
                  f"tok={u.get('input_tokens', 0) + u.get('output_tokens', 0):<5} {T.canon(what)}")
        return 0
    if a.cmd == "diff":
        d = diff(a.baseline, a.candidate)
        print(json.dumps(d, indent=2) if a.json else render(d))
        return 1 if d["first_divergence"] else 0  # same convention as diff(1)
    try:
        if a.cmd == "record":
            status, output, error = runtime.record(a.agent, a.input, a.o)
        else:
            overrides = None
            if a.overrides:
                with open(a.overrides, encoding="utf-8-sig") as f:
                    overrides = json.load(f)
            status, output, error = runtime.replay(a.trace, a.o, overrides)
    except (ValueError, OSError) as e:  # bad override file, missing trace, existing output
        status, output, error = "invalid", None, str(e)
    print(f"{status}: {error or output}")
    return 0 if status == "ok" else 2

sys.exit(main())
