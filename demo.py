"""Cross-platform demo: record, replay offline, override, diff. Fake model, fake prices."""
import os, subprocess, sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
FILES = ["traces/demo-base.jsonl", "traces/demo-same.jsonl", "traces/demo-fixed.jsonl", "traces/demo-ledger.txt"]
for f in FILES:  # only the demo's own files; other traces are left alone
    if os.path.exists(f):
        os.remove(f)
os.environ["LEDGER"] = FILES[3]
base, same, fixed = FILES[:3]

def cli(*args):
    code = subprocess.run([sys.executable, "-m", "agentreplay", *args]).returncode
    if code and not (args[0] == "diff" and code == 1):  # diff exits 1 when runs differ
        sys.exit(code)

cli("record", "examples.support_agent:run", "--input", "Refund order A17", "-o", base)
cli("replay", base, "-o", same)
cli("diff", base, same)
cli("replay", base, "--overrides", "examples/fix.json", "-o", fixed)
cli("diff", base, fixed)
with open(FILES[3]) as f:
    print(f"\nreal refunds executed: {len(f.readlines())} (from recording; replays made none)")
