"""Run each generated solution against the HumanEval unit tests and record pass/fail with the error type.

Each program runs in a separate Python process with a timeout, in a temporary directory.
Only run this on a disposable machine (e.g. Colab): it executes model-written code.

Output: results/exec_<model>_<lang>.jsonl  (+ "passed", "error_type", "error" fields)
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from datasets import load_dataset


def classify(stderr: str, timed_out: bool) -> str:
    if timed_out:
        return "Timeout"
    last = [l for l in stderr.strip().splitlines() if l.strip()]
    if not last:
        return "Unknown"
    head = last[-1].split(":")[0].strip()
    return head if head.endswith(("Error", "Exception")) or head in {"AssertionError"} else "Other"


def run_one(code: str, test: str, entry_point: str, timeout: float):
    program = f"{code}\n\n{test}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "prog.py"
        path.write_text(program, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(path)], cwd=d, capture_output=True, text=True, timeout=timeout)
            return r.returncode == 0, ("" if r.returncode == 0 else classify(r.stderr, False)), r.stderr[-800:]
        except subprocess.TimeoutExpired:
            return False, "Timeout", ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timeout", type=float, default=10.0)
    args = p.parse_args()

    ds = {r["task_id"]: r for r in load_dataset("kogi-jwu/jhumaneval", split="test")}
    for f in sorted(Path("results").glob("gen_*.jsonl")):
        out = Path("results") / f.name.replace("gen_", "exec_", 1)
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        passed = 0
        with out.open("w", encoding="utf-8") as fh:
            for r in rows:
                t = ds[r["task_id"]]
                ok, etype, err = run_one(r["code"], t["test"], t["entry_point"], args.timeout)
                passed += ok
                fh.write(json.dumps({**r, "passed": ok, "error_type": etype, "error": err}, ensure_ascii=False) + "\n")
        print(f"{f.name}: pass@1 = {passed}/{len(rows)} = {passed / len(rows):.3f}")


if __name__ == "__main__":
    main()
