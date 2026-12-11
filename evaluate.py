"""Run a multimodal model over AMMME and write a predictions file.

    python evaluate.py --list-models
    python evaluate.py --model gpt-5.5 --split sample150            # dry run
    python evaluate.py --model gpt-5.5 --split sample150 --live     # real calls
    python evaluate.py --model gpt-5.5 --split full --live --limit 50

Nothing is sent anywhere until --live is passed: the default is a dry run that
builds every request, resolves and encodes every image, and reports what would
be sent. Use it to check the split, the prompts and the image paths before
spending anything.

--live reads OPENROUTER_API_KEY from the environment (or --api-key). Supply your
own key; no credentials ship with this repository.

    export OPENROUTER_API_KEY=sk-or-...        # macOS / Linux
    setx OPENROUTER_API_KEY "sk-or-..."        # Windows, new shell afterwards

Items whose evidence image is not present are refused rather than quietly sent
as text: that is the paper's text-only ablation, worth about 0.23 AS, and it
would read as a failure to reproduce. Pass --allow-missing-images to override.

Results are cached per item under results/<run>/cache.json and written to
results/<run>/<model>.parquet, so an interrupted run resumes where it stopped.
Each row records n_images, so a text-only request is identifiable afterwards.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
BENCH = {"full": HERE / "data/ammme_qa_3185.csv",
         "sample150": HERE / "data/ammme_qa_sample150.csv"}
# evidence_paths are flat "./name" references; this is the folder they resolve
# against, so a path never depends on where the corpus originally lived.
EVIDENCE_ROOT = HERE / "data/evidence"
RESULTS = HERE / "results"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# The eleven routes evaluated in the paper. Any OpenRouter slug works via --route.
MODELS = {
    "gpt-5.5": "openai/gpt-5.5",
    "claude-opus-4.8": "anthropic/claude-opus-4.8",
    "gemini-3.5-flash": "google/gemini-3.5-flash",
    # the paper's "Gemini 3.1 Pro" is this preview build
    "gemini-3.1-pro": "google/gemini-3.1-pro-preview",
    "llama-4-maverick": "meta-llama/llama-4-maverick",
    "qwen3.7-plus": "qwen/qwen3.7-plus",
    "glm-4.6v": "z-ai/glm-4.6v",
    "seed-2.0-lite": "bytedance-seed/seed-2.0-lite",
    "qwen3-vl-8b": "qwen/qwen3-vl-8b-instruct",
    "qwen3-vl-32b": "qwen/qwen3-vl-32b-instruct",
    "qwen3-vl-235b": "qwen/qwen3-vl-235b-a22b-instruct",
}

_EXPERT = "You are an expert in asset management."
# The reasoned ("chain-of-thought") variants used for the paper's main results.
# Both end with a `Final answer:` line, which is the only part metrics.py reads.
SYSTEM_MCQ = (
    f"{_EXPERT} Think step by step about the multiple choice question. After "
    "reasoning, output a final line of the form: `Final answer: <letter(s)>` "
    "where letters are separated by commas if multiple."
)
SYSTEM_SF = (
    f"{_EXPERT} Think step by step. After reasoning, output a final line of the "
    "form: `Final answer: <answer>` with a concise direct answer (<=5 words)."
)

MAX_PX = 1568          # long-edge cap applied before encoding
MAX_TOKENS = 4096
TEMPERATURE = 0.0
MIME = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp", ".gif": "gif"}


def resolve(rel: str) -> Path:
    """Turn an evidence_paths entry ("./name.png") into a real path."""
    return EVIDENCE_ROOT / rel.removeprefix("./")


def encode_image(rel: str) -> str | None:
    """Return a data: URL for one evidence file, downscaled to MAX_PX long edge.

    Returns None for a path that is not an image (the table CSVs) or is absent,
    which is expected here: only the demo subset's images ship with the bundle.
    """
    suffix = Path(rel).suffix.lower()
    if suffix not in MIME:
        return None
    path = resolve(rel)
    if not path.exists():
        return None
    try:
        from PIL import Image
    except ImportError:
        raw = path.read_bytes()
        return f"data:image/{MIME[suffix]};base64,{base64.b64encode(raw).decode()}"

    with Image.open(path) as im:
        im = im.convert("RGB") if im.mode not in ("RGB", "L") else im
        if max(im.size) > MAX_PX:
            scale = MAX_PX / max(im.size)
            im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))))
        buf = io.BytesIO()
        fmt = "JPEG" if suffix in (".jpg", ".jpeg", ".webp") else "PNG"
        im.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/{'jpeg' if fmt == 'JPEG' else 'png'};base64,{b64}"


def build_messages(row: pd.Series) -> tuple[list[dict], int]:
    """(messages, n_images) for one item. Images precede the question text."""
    system = SYSTEM_MCQ if row["q_type"] == "multiple_choice" else SYSTEM_SF
    parts, n = [], 0
    for rel in [p for p in str(row["evidence_paths"]).split(" ; ") if p]:
        url = encode_image(rel)
        if url:
            parts.append({"type": "image_url", "image_url": {"url": url}})
            n += 1
    parts.append({"type": "text", "text": str(row["question"]).strip()})
    return [{"role": "system", "content": system},
            {"role": "user", "content": parts}], n


def call(route: str, messages: list[dict], api_key: str, timeout: int = 300) -> dict:
    resp = requests.post(
        OPENROUTER_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": route, "messages": messages,
              "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gemini-3.5-flash", help="key from --list-models")
    ap.add_argument("--route", default=None, help="override with any OpenRouter slug")
    ap.add_argument("--split", default="sample150", choices=sorted(BENCH))
    ap.add_argument("--limit", type=int, default=None, help="first N items only")
    ap.add_argument("--live", action="store_true",
                    help="actually call the API (default: dry run, no network)")
    ap.add_argument("--api-key", default=None, help="defaults to $OPENROUTER_API_KEY")
    ap.add_argument("--allow-missing-images", action="store_true",
                    help="send items whose image is absent as text only "
                         "(refused by default: that is the text-only ablation)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args()

    if args.list_models:
        for k, v in MODELS.items():
            print(f"  {k:<18} {v}")
        return

    route = args.route or MODELS.get(args.model)
    if route is None:
        raise SystemExit(f"unknown model {args.model!r}; see --list-models")

    df = pd.read_csv(BENCH[args.split])
    if args.limit:
        df = df.head(args.limit)

    run_dir = RESULTS / (args.run_name or f"{args.split}_{args.model}")
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_path = run_dir / "cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    todo = df[~df["qid"].isin([k for k, v in cache.items() if v.get("ok")])]
    print(f"split={args.split}  model={args.model}  route={route}")
    print(f"items={len(df)}  cached={len(df) - len(todo)}  to do={len(todo)}")

    # Counted for both paths. An item whose image is absent would otherwise be
    # sent as text only and stored as an ordinary result: silently the paper's
    # text-only ablation, which costs about 0.23 AS, so the run would look like
    # a failure to reproduce rather than a missing input.
    missing_files = starved = n_img = 0
    for _, r in todo.iterrows():
        _, k = build_messages(r)
        n_img += k
        gone = sum(1 for p in str(r["evidence_paths"]).split(" ; ")
                   if p and Path(p).suffix.lower() in MIME and not resolve(p).exists())
        missing_files += gone
        starved += gone > 0

    if not args.live:
        print(f"\nDRY RUN: nothing was sent.")
        print(f"  requests that would be made : {len(todo)}")
        print(f"  images that would be encoded: {n_img}")
        if missing_files:
            print(f"  image files not in bundle   : {missing_files}  "
                  f"({starved} of {len(todo)} items would go out text-only)")
        if len(todo):
            msgs, k = build_messages(todo.iloc[0])
            print(f"\n  first request: {todo.iloc[0]['qid']}  ({k} image(s))")
            print(f"    system: {msgs[0]['content'][:90]}...")
            print(f"    user  : {msgs[1]['content'][-1]['text'][:90]}...")
        print("\n  re-run with --live and OPENROUTER_API_KEY set to execute.")
        return

    if starved and not args.allow_missing_images:
        raise SystemExit(
            f"\nRefusing to run: {starved} of {len(todo)} items have no image file "
            f"({missing_files} files missing).\n"
            f"They would be sent as text only, which is the paper's text-only "
            f"ablation, not its main setting,\nand costs roughly 0.23 AS. The "
            f"results would look like a failure to reproduce.\n\n"
            f"  The bundle ships images for the 150-item demo subset only; "
            f"the full corpus is about 690 MiB.\n"
            f"  Use --split sample150, or point data/evidence/ at the complete "
            f"corpus,\n  which is on Hugging Face (see README.md).\n"
            f"  To send them text-only on purpose, pass --allow-missing-images.")
    if starved:
        print(f"\n!! {starved} of {len(todo)} items have no image and will be sent "
              f"TEXT-ONLY ({missing_files} files missing).\n"
              f"!! This is the text-only ablation, not the paper's main setting.")

    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set. Export your own key, or "
                         "pass --api-key. No key ships with this bundle.")

    for i, (_, r) in enumerate(todo.iterrows(), 1):
        messages, n_sent = build_messages(r)
        rec = {"qid": r["qid"], "model_key": args.model, "route": route,
               "q_type": r["q_type"], "domain": r["domain"],
               "sub_category": r["sub_category"], "gold": r["answer"],
               "n_images": n_sent,
               "ts": datetime.now(timezone.utc).isoformat()}
        try:
            data = call(route, messages, api_key)
            choice = (data.get("choices") or [{}])[0]
            usage = data.get("usage") or {}
            rec |= {"pred_text": (choice.get("message") or {}).get("content") or "",
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "error": None, "ok": True}
        except Exception as exc:                       # transport / HTTP / timeout
            rec |= {"pred_text": "", "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "ok": False}
            time.sleep(2)
        cache[r["qid"]] = rec
        if i % 10 == 0 or i == len(todo):
            cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
            done = sum(1 for v in cache.values() if v.get("ok"))
            print(f"  {i}/{len(todo)}  ok={done}", flush=True)

    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    out = pd.DataFrame([v for v in cache.values() if v.get("ok")])
    if len(out):
        out.drop(columns=["ok"]).to_parquet(run_dir / f"{args.model}.parquet", index=False)
        print(f"\nwrote {run_dir / (args.model + '.parquet')}  ({len(out)} rows)")
        print("score it with:  python judge.py  then  python analyze.py")


if __name__ == "__main__":
    main()
