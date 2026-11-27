# Japanese Code Generation Evaluation (JHumanEval)

Do code LLMs write worse code when the task is written in **Japanese** instead of English? This project runs open code models on **JHumanEval** — the 164 HumanEval problems with hand-checked Japanese descriptions — once with the Japanese prompt and once with the original English prompt, executes every solution against the unit tests, and then reviews the failures by hand the way an AI-training code reviewer would.

> Status: work in progress

## Why this project

Code evaluation is one of the main kinds of AI training work: checking whether model-written code is correct, finding the bug, explaining the root cause, and writing the fix. Doing it well needs both programming skill and careful, reproducible evaluation. Asking the same tasks in two languages isolates one variable — the language of the instructions — so any drop in quality can be measured on identical problems.

## Data and models

- **Data**: [JHumanEval](https://huggingface.co/datasets/kogi-jwu/jhumaneval) (Kuramitsu Lab, MIT license): 164 Python problems with Japanese and English docstrings and the original HumanEval tests.
- **Models**: Qwen2.5-Coder-Instruct 0.5B / 1.5B / 3B (small enough for a free Colab GPU). Greedy decoding, so the score is pass@1.

## Method

| Step | Script | Output |
|---|---|---|
| 1. Generate (ja and en prompts) | `scripts/generate.py` | `results/gen_<model>_<lang>.jsonl` |
| 2. Execute against unit tests | `scripts/execute.py` | `results/exec_<model>_<lang>.jsonl` (pass/fail + error type) |
| 3. Summarize | `scripts/analyze.py` | `pass_at_1.csv`, `error_types.csv`, `lang_flips_<model>.csv` |
| 4. Human code review of failures | `scripts/make_review_sheet.py` | `review_sheet_<model>_<lang>.csv` |

- Each solution runs in a separate process with a 10-second timeout (`Timeout`, `AssertionError`, `SyntaxError`, `NameError`, ... are recorded).
- **Language flips**: tasks a model solves in one language but not the other. These are the most informative cases to review.
- **Human review**: for 15 failed solutions per setting I record the bug location, root cause, a minimal fix (re-tested), and a severity.

## Results

_To be filled in after experiments._

| Model | pass@1 (English prompt) | pass@1 (Japanese prompt) | Difference |
|---|---|---|---|
| qwen-coder-0.5b | | | |
| qwen-coder-1.5b | | | |
| qwen-coder-3b | | | |

**Most common failure types**

- _TBD_

**Reviewed examples** (bug → root cause → fix)

- _TBD_

## Reproduce

Open `colab_pipeline.ipynb` in Google Colab (T4 GPU) and run the cells in order, or locally:

```bash
pip install -r requirements.txt
python scripts/generate.py --models qwen-coder-1.5b --langs ja en
python scripts/execute.py        # runs model-written code: use a disposable environment
python scripts/analyze.py
python scripts/make_review_sheet.py --model qwen-coder-1.5b --lang ja
```

## Limitations

- HumanEval problems are short, self-contained functions; real-world code review (multi-file repos, agents) is harder.
- HumanEval is widely used and may be partly contained in model training data.
- Greedy pass@1 only; sampling-based pass@k would need more compute.

## License

Code: MIT. Data: JHumanEval (MIT), based on OpenAI HumanEval (MIT).
