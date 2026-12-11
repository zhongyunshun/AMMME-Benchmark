"""Score short-form predictions with an LLM judge (SF-LLMJ).

    python judge.py --run sample150_gpt-5.5              # dry run
    python judge.py --run sample150_gpt-5.5 --live

SF-EM is deliberately strict: it takes an at-most-five-word answer and compares
it verbatim, with a numeric tolerance. It therefore marks a correct answer wrong
whenever the model phrases it differently ("Fan Room" vs "FAN RM"). SF-LLMJ is
the second short-form grader, and the paper reports the average of the two as
S_SF, so neither grader alone decides a short-form item.

Only short-form items are judged; MCQ items are scored by exact set match and
never reach this script. As with evaluate.py, nothing is sent without --live,
and the key comes from your own OPENROUTER_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# The judge used for every SF-LLMJ number in the paper.
JUDGE_ROUTE = "google/gemini-3.5-flash"
JUDGE_MAX_TOKENS = 1024      # 256 truncated a small fraction of replies mid-verdict

RUBRIC = (
    "You are an impartial judge evaluating whether a model's short-form answer "
    "matches the gold answer to a question about asset management. "
    "Consider semantic equivalence: numbers with different units or formatting "
    "that mean the same thing should match; tickers and acronyms are case-insensitive; "
    "small spelling variants of the same entity are correct. "
    "Output ONLY one of: `CORRECT` or `INCORRECT`. No explanation."
)


def build_messages(question: str, gold: str, prediction: str) -> list[dict]:
    return [
        {"role": "system", "content": RUBRIC},
        {"role": "user", "content": (f"Question: {question}\n"
                                     f"Gold answer: {gold}\n"
                                     f"Model answer: {prediction}")},
    ]


def parse_verdict(content: str | None) -> int | None:
    """1 for CORRECT, 0 for INCORRECT, None when the reply is neither."""
    if not content:
        return None
    t = content.strip().upper()
    if "INCORRECT" in t:
        return 0
    if "CORRECT" in t:
        return 1
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a directory name under results/")
    ap.add_argument("--live", action="store_true", help="actually call the judge")
    ap.add_argument("--api-key", default=None, help="defaults to $OPENROUTER_API_KEY")
    args = ap.parse_args()

    run_dir = RESULTS / args.run
    parquets = [p for p in sorted(run_dir.glob("*.parquet"))
                if p.name != "sf_verdicts.parquet"]
    if not parquets:
        raise SystemExit(f"no prediction parquet under {run_dir}")
    preds = pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True)

    bench = pd.read_csv(HERE / "data/ammme_qa_3185.csv").set_index("qid")
    sf = preds[preds["q_type"] == "short_form"].copy()
    sf["question"] = sf["qid"].map(bench["question"])
    print(f"run={args.run}  predictions={len(preds)}  short-form to judge={len(sf)}")

    cache_path = run_dir / "judge_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = sf[~sf.apply(lambda r: f"{r.qid}|{r.model_key}" in cache, axis=1)]
    print(f"cached={len(sf) - len(todo)}  to do={len(todo)}")

    if not args.live:
        print("\nDRY RUN: nothing was sent.")
        print(f"  judge route: {JUDGE_ROUTE}")
        if len(todo):
            r = todo.iloc[0]
            m = build_messages(r["question"], r["gold"], r["pred_text"])
            print(f"  first request: {r.qid}")
            print(f"    {m[1]['content'][:200]}...")
        print("\n  re-run with --live and OPENROUTER_API_KEY set to execute.")
        return

    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set. Export your own key, or "
                         "pass --api-key. No key ships with this bundle.")

    for i, (_, r) in enumerate(todo.iterrows(), 1):
        key = f"{r.qid}|{r.model_key}"
        try:
            resp = requests.post(
                OPENROUTER_URL,
                headers={"Authorization": f"Bearer {api_key}",
                         "Content-Type": "application/json"},
                json={"model": JUDGE_ROUTE,
                      "messages": build_messages(r["question"], r["gold"], r["pred_text"]),
                      "max_tokens": JUDGE_MAX_TOKENS, "temperature": 0},
                timeout=180,
            )
            resp.raise_for_status()
            content = ((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content")
            cache[key] = {"qid": r.qid, "model_key": r.model_key,
                          "sf_llmj": parse_verdict(content), "error": None}
        except Exception as exc:
            cache[key] = {"qid": r.qid, "model_key": r.model_key, "sf_llmj": None,
                          "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        if i % 10 == 0 or i == len(todo):
            cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
            print(f"  {i}/{len(todo)}", flush=True)

    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    out = pd.DataFrame(list(cache.values()))[["qid", "model_key", "sf_llmj"]]
    out.to_parquet(run_dir / "sf_verdicts.parquet", index=False)
    ok = out["sf_llmj"].notna().sum()
    print(f"\nwrote {run_dir / 'sf_verdicts.parquet'}  ({ok}/{len(out)} parsed)")


if __name__ == "__main__":
    main()
