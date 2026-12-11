"""Reproduce the main results table of the paper from the shipped predictions.

    python analyze.py                 # Overall + the three domain blocks
    python analyze.py --check         # verify every cell against the published table
    python analyze.py --block Overall

Everything is recomputed from data/predictions/*.parquet with the scoring in
metrics.py; nothing is read back from a cached results file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from metrics import mcq_acc, mcq_falsepos_rate, s_sf, sf_em

HERE = Path(__file__).resolve().parent
PRED = HERE / "data/predictions/b1_reasoned.parquet"
VERD = HERE / "data/predictions/b1_reasoned_sf_verdicts.parquet"

DISPLAY = {
    "gpt-5.5": "GPT-5.5", "claude-opus-4.8": "Claude Opus 4.8",
    "gemini-3.1-pro": "Gemini 3.1 Pro", "gemini-3.5-flash": "Gemini 3.5 Flash",
    "qwen3.7-plus": "Qwen3.7-Plus", "seed-2.0-lite": "Seed 2.0 Lite",
    "qwen3-vl-235b": "Qwen3-VL-235B", "glm-4.6v": "GLM-4.6V",
    "qwen3-vl-32b": "Qwen3-VL-32B", "llama-4-maverick": "Llama-4 Maverick",
    "qwen3-vl-8b": "Qwen3-VL-8B",
}

# Table 2 of the paper, all four blocks, for --check. Values and block
# sizes are transcribed from the table source, metrics in the order
# MCQ-Acc, SF-EM, SF-LLMJ, P_H, AS.
PUBLISHED = {
    "Overall": {
        "gpt-5.5": (0.652, 0.385, 0.778, 0.131, 0.636),
        "claude-opus-4.8": (0.659, 0.319, 0.789, 0.125, 0.636),
        "gemini-3.1-pro": (0.584, 0.331, 0.742, 0.108, 0.573),
        "gemini-3.5-flash": (0.562, 0.356, 0.738, 0.163, 0.559),
        "qwen3.7-plus": (0.56, 0.324, 0.759, 0.181, 0.556),
        "seed-2.0-lite": (0.56, 0.3, 0.675, 0.169, 0.543),
        "qwen3-vl-235b": (0.495, 0.269, 0.619, 0.195, 0.484),
        "glm-4.6v": (0.446, 0.273, 0.597, 0.214, 0.444),
        "qwen3-vl-32b": (0.44, 0.226, 0.569, 0.222, 0.43),
        "qwen3-vl-8b": (0.361, 0.22, 0.494, 0.196, 0.36),
        "llama-4-maverick": (0.346, 0.241, 0.547, 0.277, 0.357),
    },
    "Physical": {
        "gpt-5.5": (0.589, 0.217, 0.795, 0.147, 0.557),
        "claude-opus-4.8": (0.622, 0.173, 0.823, 0.143, 0.574),
        "gemini-3.1-pro": (0.533, 0.197, 0.751, 0.105, 0.51),
        "gemini-3.5-flash": (0.556, 0.237, 0.811, 0.157, 0.544),
        "qwen3.7-plus": (0.563, 0.213, 0.811, 0.164, 0.544),
        "seed-2.0-lite": (0.543, 0.185, 0.707, 0.152, 0.505),
        "qwen3-vl-235b": (0.513, 0.181, 0.739, 0.157, 0.492),
        "glm-4.6v": (0.475, 0.193, 0.663, 0.166, 0.456),
        "qwen3-vl-32b": (0.464, 0.169, 0.703, 0.168, 0.453),
        "qwen3-vl-8b": (0.429, 0.149, 0.627, 0.179, 0.413),
        "llama-4-maverick": (0.421, 0.149, 0.647, 0.187, 0.412),
    },
    "Financial": {
        "gpt-5.5": (0.66, 0.482, 0.778, 0.131, 0.655),
        "claude-opus-4.8": (0.668, 0.412, 0.762, 0.12, 0.654),
        "gemini-3.1-pro": (0.584, 0.388, 0.721, 0.106, 0.579),
        "gemini-3.5-flash": (0.558, 0.407, 0.669, 0.162, 0.555),
        "qwen3.7-plus": (0.563, 0.371, 0.713, 0.179, 0.56),
        "seed-2.0-lite": (0.556, 0.358, 0.64, 0.173, 0.546),
        "qwen3-vl-235b": (0.464, 0.301, 0.531, 0.211, 0.456),
        "glm-4.6v": (0.425, 0.295, 0.523, 0.228, 0.422),
        "qwen3-vl-32b": (0.416, 0.257, 0.493, 0.239, 0.409),
        "qwen3-vl-8b": (0.327, 0.247, 0.415, 0.207, 0.328),
        "llama-4-maverick": (0.313, 0.266, 0.45, 0.301, 0.32),
    },
    "Crypto": {
        "gpt-5.5": (0.682, 0.444, 0.737, 0.114, 0.662),
        "claude-opus-4.8": (0.656, 0.343, 0.808, 0.129, 0.638),
        "gemini-3.1-pro": (0.641, 0.455, 0.798, 0.122, 0.638),
        "gemini-3.5-flash": (0.589, 0.465, 0.808, 0.171, 0.6),
        "qwen3.7-plus": (0.539, 0.424, 0.798, 0.212, 0.555),
        "seed-2.0-lite": (0.598, 0.374, 0.727, 0.169, 0.587),
        "qwen3-vl-235b": (0.63, 0.374, 0.646, 0.155, 0.603),
        "glm-4.6v": (0.522, 0.394, 0.707, 0.2, 0.528),
        "qwen3-vl-32b": (0.531, 0.253, 0.515, 0.202, 0.498),
        "qwen3-vl-8b": (0.458, 0.303, 0.455, 0.162, 0.44),
        "llama-4-maverick": (0.429, 0.384, 0.657, 0.258, 0.449),
    },
}

# (MCQ, short-form) item counts printed in each block header.
PUBLISHED_SIZES = {
    "Overall": (2468, 717),
    "Physical": (394, 249),
    "Financial": (1731, 369),
    "Crypto": (343, 99),
}


def score(preds: pd.DataFrame, verdicts: pd.DataFrame) -> pd.DataFrame:
    """Attach the per-item metric columns. MCQ rows get mcq_acc/p_h, short-form
    rows get sf_em and (after merging the judge verdict) s_sf; `item_score` is
    the per-item value AS averages over."""
    df = preds.merge(verdicts.drop_duplicates(["qid", "model_key"]),
                     on=["qid", "model_key"], how="left")
    # stored as nullable Int64; force plain float so missing verdicts become NaN
    # rather than pd.NA, which cannot be used in a boolean test
    df["sf_llmj"] = pd.to_numeric(df["sf_llmj"], errors="coerce").astype("float64")
    is_mc = df["q_type"] == "multiple_choice"

    for c in ("mcq_acc", "p_h", "sf_em", "s_sf"):
        df[c] = pd.NA
    df.loc[is_mc, "mcq_acc"] = [mcq_acc(p, g) for p, g in
                                zip(df.loc[is_mc, "pred_text"], df.loc[is_mc, "gold"])]
    df.loc[is_mc, "p_h"] = [mcq_falsepos_rate(p, g) for p, g in
                            zip(df.loc[is_mc, "pred_text"], df.loc[is_mc, "gold"])]
    df.loc[~is_mc, "sf_em"] = [sf_em(p, g) for p, g in
                               zip(df.loc[~is_mc, "pred_text"], df.loc[~is_mc, "gold"])]
    df.loc[~is_mc, "s_sf"] = [s_sf(e, j) for e, j in
                              zip(df.loc[~is_mc, "sf_em"], df.loc[~is_mc, "sf_llmj"])]
    df["item_score"] = df["mcq_acc"].where(is_mc, df["s_sf"])
    return df


def block(df: pd.DataFrame) -> pd.DataFrame:
    """One results block: a row per model, sorted by AS."""
    rows = []
    for key, g in df.groupby("model_key"):
        mc, sf = g[g.q_type == "multiple_choice"], g[g.q_type != "multiple_choice"]
        rows.append({
            "Model": DISPLAY.get(key, key), "model_key": key,
            "MCQ-Acc": mc.mcq_acc.mean(), "SF-EM": sf.sf_em.mean(),
            "SF-LLMJ": sf.sf_llmj.mean(), "P_H": mc.p_h.mean(),
            "AS": g.item_score.mean(),
            "Tok/q": (g.prompt_tokens + g.completion_tokens).mean(),
        })
    return pd.DataFrame(rows).sort_values("AS", ascending=False).reset_index(drop=True)


def show(name: str, b: pd.DataFrame, n_mc: int, n_sf: int) -> None:
    print(f"\n{name} ({n_mc:,} MCQ / {n_sf:,} SF)")
    print(f"  {'Model':<18}{'MCQ-Acc':>9}{'SF-EM':>8}{'SF-LLMJ':>9}{'P_H':>8}{'AS':>8}{'Tok/q':>9}")
    for _, r in b.iterrows():
        print(f"  {r.Model:<18}{r['MCQ-Acc']:9.3f}{r['SF-EM']:8.3f}{r['SF-LLMJ']:9.3f}"
              f"{r['P_H']:8.3f}{r['AS']:8.3f}{r['Tok/q']:9,.0f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", default=None,
                    help="Overall | Physical | Financial | Crypto (default: all)")
    ap.add_argument("--check", action="store_true",
                    help="check every block against the published table")
    args = ap.parse_args()

    scored = score(pd.read_parquet(PRED), pd.read_parquet(VERD))
    n_items = scored.qid.nunique()
    print(f"loaded {len(scored):,} predictions: {scored.model_key.nunique()} models "
          f"x {n_items:,} items")

    blocks = {"Overall": scored}
    for dom in ("Physical", "Financial", "Crypto"):
        blocks[dom] = scored[scored.domain == dom]
    for name, sub in blocks.items():
        if args.block and name != args.block:
            continue
        one = sub[sub.model_key == sub.model_key.iloc[0]]
        show(name, block(sub), int((one.q_type == "multiple_choice").sum()),
             int((one.q_type != "multiple_choice").sum()))

    if args.check:
        print("\nrecomputed vs published (rounded to 3 decimals)")
        bad = total = 0
        for name in ("Overall", "Physical", "Financial", "Crypto"):
            sub = blocks[name]
            b = block(sub).set_index("model_key")
            one = sub[sub.model_key == sub.model_key.iloc[0]]
            got_size = (int((one.q_type == "multiple_choice").sum()),
                        int((one.q_type != "multiple_choice").sum()))
            want_size = PUBLISHED_SIZES[name]
            size_ok = got_size == want_size
            print(f"\n  {name}  {got_size[0]:,} MCQ / {got_size[1]:,} SF"
                  f"   block size {'matches' if size_ok else f'DIFFERS from {want_size}'}")
            for k, pub in PUBLISHED[name].items():
                row = ""
                for metric, want in zip(("MCQ-Acc", "SF-EM", "SF-LLMJ", "P_H", "AS"), pub):
                    total += 1
                    got = round(float(b.loc[k, metric]), 3)
                    ok = got == want
                    bad += not ok
                    row += (f"{got:.3f}" if ok else f"{got:.3f}!={want:.3f}").rjust(13)
                print(f"    {DISPLAY[k]:<18}{row}")
        print(f"\n  {total - bad}/{total} cells match the published table"
              + ("  (exact reproduction)" if not bad else ""))

if __name__ == "__main__":
    main()
