import os, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = None

def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)

class Day7(unittest.TestCase):
    @unittest.skipUnless(tomllib, "tomllib needs Python 3.11+")
    def test_pyproject_has_zero_dependencies_and_entrypoint(self):
        with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
            project = tomllib.load(f)["project"]
        self.assertEqual(project["dependencies"], [])
        self.assertEqual(project["scripts"]["agentreplay"], "agentreplay.__main__:main")

    def test_cli_version_flag(self):
        p = run("-m", "agentreplay", "--version")
        self.assertEqual(p.returncode, 0)
        self.assertIn("0.1.0", p.stdout)

    def test_quickstart_example_generates_replayable_and_diffable_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, bad, again = (os.path.join(tmp, n) for n in ("base.jsonl", "bad.jsonl", "again.jsonl"))
            for mode, path in (("baseline", base), ("regression", bad)):
                self.assertEqual(run("examples/quickstart_agent.py", "--mode", mode, "-o", path).returncode, 0)
            self.assertEqual(run("-m", "agentreplay", "replay", base, "-o", again).returncode, 0)
            p = run("-m", "agentreplay", "diff", base, bad, "--fail-on", "drift,loop")
            self.assertEqual(p.returncode, 1)
            self.assertIn("drift:", p.stdout)
            self.assertIn("loop:", p.stdout)

if __name__ == "__main__":
    unittest.main()
