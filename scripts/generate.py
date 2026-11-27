"""Generate Python solutions for JHumanEval with open code LLMs, prompting in Japanese and in English.

JHumanEval (kogi-jwu/jhumaneval, MIT): the 164 HumanEval problems with hand-checked Japanese docstrings.
Each problem is asked twice: with the Japanese prompt and with the original English prompt, so the
effect of the prompt language can be measured on exactly the same tasks.

Output: results/gen_<model>_<lang>.jsonl  ({"task_id", "lang", "raw", "code"} per line)
"""
import argparse
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "qwen-coder-0.5b": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    "qwen-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "qwen-coder-3b": "Qwen/Qwen2.5-Coder-3B-Instruct",
}
INSTR = {
    "ja": "次のPython関数を完成させてください。関数全体を1つの```python```コードブロックで出力し、説明は書かないでください。\n\n",
    "en": "Complete the following Python function. Output the whole function in a single ```python``` code block, with no explanation.\n\n",
}


def extract_code(text: str, prompt: str, entry_point: str) -> str:
    """Take the first fenced code block (or the raw text); prepend the prompt if the function is missing."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    if f"def {entry_point}" not in code:
        code = prompt + code  # model returned only the body
    return code


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["qwen-coder-1.5b"], choices=list(MODELS))
    p.add_argument("--langs", nargs="+", default=["ja", "en"], choices=["ja", "en"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()

    ds = load_dataset("kogi-jwu/jhumaneval", split="test")
    if args.limit:
        ds = ds.select(range(args.limit))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path("results"); out_dir.mkdir(exist_ok=True)

    for name in args.models:
        tok = AutoTokenizer.from_pretrained(MODELS[name], padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(MODELS[name], torch_dtype=dtype).to(device).eval()
        for lang in args.langs:
            key = "prompt" if lang == "ja" else "prompt_en"
            rows = list(ds)
            path = out_dir / f"gen_{name}_{lang}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for i in range(0, len(rows), args.batch):
                    chunk = rows[i:i + args.batch]
                    msgs = [tok.apply_chat_template([{"role": "user", "content": INSTR[lang] + r[key]}],
                                                    tokenize=False, add_generation_prompt=True) for r in chunk]
                    enc = tok(msgs, return_tensors="pt", padding=True).to(device)
                    with torch.no_grad():
                        gen = model.generate(**enc, max_new_tokens=512, do_sample=False)  # greedy -> pass@1
                    texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    for r, t in zip(chunk, texts):
                        f.write(json.dumps({"task_id": r["task_id"], "lang": lang, "raw": t,
                                            "code": extract_code(t, r[key], r["entry_point"])},
                                           ensure_ascii=False) + "\n")
                    print(f"{name} {lang}: {min(i + args.batch, len(rows))}/{len(rows)}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
