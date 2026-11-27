"""Build a code-review sheet from failed solutions, for writing human reviews like an AI-training code reviewer.

For each sampled failure the sheet shows the task, the model's code, and the test error. The reviewer fills in:
where the bug is, the root cause, a minimal fix, and a severity, then re-runs the fix with execute.py logic.

Output: results/review_sheet_<model>_<lang>.csv
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd
from datasets import load_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen-coder-1.5b")
    p.add_argument("--lang", default="ja", choices=["ja", "en"])
    p.add_argument("--n", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ds = {r["task_id"]: r for r in load_dataset("kogi-jwu/jhumaneval", split="test")}
    rows = [json.loads(l) for l in Path(f"results/exec_{args.model}_{args.lang}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    failed = [r for r in rows if not r["passed"]]
    picks = random.Random(args.seed).sample(failed, min(args.n, len(failed)))
    key = "prompt" if args.lang == "ja" else "prompt_en"
    sheet = [{"task_id": r["task_id"], "task_prompt": ds[r["task_id"]][key], "model_code": r["code"],
              "error_type": r["error_type"], "error_tail": r["error"][-300:],
              "bug_location (line / expression)": "", "root_cause": "", "minimal_fix": "",
              "severity (minor/major/critical)": "", "fix_passes_tests (y/n)": "", "notes": ""} for r in picks]
    out = Path(f"results/review_sheet_{args.model}_{args.lang}.csv")
    pd.DataFrame(sheet).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(sheet)} failed solutions to {out}")


if __name__ == "__main__":
    main()
