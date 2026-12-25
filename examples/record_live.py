"""py -m examples.record_live [TICKER]  -> records one live run to a new trace file."""
import sys, time
from agentreplay import runtime

sys.stdout.reconfigure(errors="replace")
path = f"traces/ticker-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
ticker = sys.argv[1] if len(sys.argv) > 1 else "ACME"
status, output, error = runtime.record("examples.ticker_brief_agent:run", ticker, path)
print(f"{status}: {error or output}\ntrace: {path}")
sys.exit(0 if status == "ok" else 2)
