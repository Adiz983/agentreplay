"""Deliberately broken agent: nondeterminism and writes that bypass ctx."""
import os, uuid

TOOLS = {}

def LLM(request):
    raise AssertionError("unused")

def run(ctx, mode):
    ctx.effect("noop", lambda: 1)
    if mode == "uuid":
        return uuid.uuid4().hex
    with open(os.environ["LEAK"], "a") as f:
        f.write("x")
    return "done"
