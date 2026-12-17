# Validates the HumanEval Docker sandbox: canonical solutions must pass, empty stubs must fail, and the network must be blocked.
import os, subprocess, tempfile, pandas as pd
D = os.path.join(os.environ["GF_DATA"], "bench_data"); he = pd.read_parquet(D + "/humaneval.parquet")
IMAGE = os.environ.get("SANDBOX_IMAGE", "python:3.11-slim")
def run_program(src):
    with tempfile.TemporaryDirectory() as td:
        fn = os.path.join(td, "prog.py"); open(fn, "w").write(src)
        p = subprocess.run(["docker", "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "--memory", "512m", "--cpus", "1", "--pids-limit", "64", "--user", "nobody",
                            "-v", f"{fn}:/prog.py:ro", "--entrypoint", "python3", IMAGE, "/prog.py"], capture_output=True, timeout=60)
        return p.returncode == 0
ok_can = bad_stub = 0; n = 20
for _, r in he.head(n).iterrows():
    ok_can += run_program(r["prompt"] + r["canonical_solution"] + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n")
    bad_stub += (not run_program(r["prompt"] + "\n    pass\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n"))
print(f"SANDBOX canonical passes {ok_can}/{n}; empty stub fails {bad_stub}/{n}")
print("SANDBOX network blocked:", not run_program("import urllib.request\nurllib.request.urlopen('http://1.1.1.1', timeout=3)\n"))
