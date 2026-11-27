"""Summarize pass@1 by model and prompt language, error types, and tasks that pass in one language only.

Outputs:
  results/pass_at_1.csv         - model, lang, n, passed, pass@1
  results/error_types.csv       - model, lang, error_type, count
  results/lang_flips_<model>.csv - tasks solved in English but not Japanese (and the reverse)
"""
from pathlib import Path
import json

import pandas as pd


def main():
    rows = []
    for f in sorted(Path("results").glob("exec_*.jsonl")):
        model = f.stem[len("exec_"):].rsplit("_", 1)[0]
        for l in f.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                rows.append({"model": model, "lang": d["lang"], "task_id": d["task_id"],
                             "passed": d["passed"], "error_type": d["error_type"] or "passed"})
    df = pd.DataFrame(rows)

    p1 = df.groupby(["model", "lang"]).agg(n=("passed", "size"), passed=("passed", "sum")).reset_index()
    p1["pass@1"] = (p1["passed"] / p1["n"]).round(3)
    p1.to_csv("results/pass_at_1.csv", index=False)
    print(p1.to_string(index=False))

    errs = df[~df["passed"]].groupby(["model", "lang", "error_type"]).size().reset_index(name="count")
    errs.to_csv("results/error_types.csv", index=False)
    print(errs.to_string(index=False))

    for model, g in df.groupby("model"):
        wide = g.pivot(index="task_id", columns="lang", values="passed")
        if {"ja", "en"} <= set(wide.columns):
            flips = wide[wide["ja"] != wide["en"]].reset_index()
            flips["solved_only_in"] = flips.apply(lambda r: "en" if r["en"] else "ja", axis=1)
            flips.to_csv(f"results/lang_flips_{model}.csv", index=False)
            print(f"{model}: {int((flips['solved_only_in'] == 'en').sum())} tasks solved only in English, "
                  f"{int((flips['solved_only_in'] == 'ja').sum())} only in Japanese")


if __name__ == "__main__":
    main()
