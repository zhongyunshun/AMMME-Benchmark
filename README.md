# AMMME: evaluation and analysis code

Code and data for the AAAI-27 paper *AMMME: A Multimodal Benchmark for
Asset-Management Reasoning across Financial, Physical, and Digital Assets*.

Everything needed to run the code is in this repository. The complete evidence
corpus is a separate download from Hugging Face (see *What ships, and what does
not* below).

---

## Contents

```
README.md                             this file
DATASHEET.md                          dataset documentation (Gebru et al. template)
LICENSE                               MIT licence for the code
LICENSE-DATA.md                       CC BY 4.0 notice for the benchmark data
requirements.txt                      Python dependencies
metrics.py                            scoring: MCQ-Acc, P_H, SF-EM, S_SF, AS
evaluate.py                           run a model over the benchmark
judge.py                              LLM judge for short-form answers (SF-LLMJ)
analyze.py                            reproduce the main results table
qa_visualization.ipynb                render chosen QA pairs with their images
data/
  ammme_qa_3185.csv                   the benchmark: 3,185 items
  ammme_qa_sample150.csv              150-item demo subset (see below)
  evidence/                           evidence files, one flat folder
  predictions/
    b1_reasoned.parquet               11 models x 3,185 items, raw outputs (brotli)
    b1_reasoned_sf_verdicts.parquet   judge verdicts for the short-form items
```

### The benchmark table

One row per item, nine columns:

| column | meaning |
| --- | --- |
| `qid` | stable item id: `ammme_<hash>`, or `lc150_lcNNN` for 158 of the long-context items |
| `domain` | Financial / Physical / Crypto |
| `sub_category` | one of 18 codes (BF, TI, DTI, WWI, EU, PEQ-P, ..., DA) |
| `q_type` | `multiple_choice` (2,468) or `short_form` (717) |
| `data_class` | evidence carrier, 7 classes |
| `task_tag` | dominant reasoning type, 5 classes |
| `question` | question stem; for MCQ the options are part of the stem |
| `answer` | verified answer; MCQ answers are comma-separated letters |
| `evidence_paths` | ` ; `-separated evidence files as `./name`, resolved against `data/evidence/` |

`DATASHEET.md` documents the corpus itself: how it was collected and verified,
what each column means, the licensing position of every source stream, and the
scoring conventions and coverage limits a user should know about.

### Evidence paths

Every item names its evidence as a flat `./name` reference, resolved against
`data/evidence/`. The corpus originally lived across seven directory trees, and
93 basenames occurred in more than one of them: the 58 groups that were
byte-identical collapse to a single file, and the 35 groups that were genuinely
different images sharing a name were disambiguated with their source folder
(`seattle_3269390_1__backyard.jpg`). No file was overwritten, and every path in
the table resolves to exactly the bytes it pointed to before.

### What ships, and what does not

This repository carries images for a **150-item subset** covering **all 18
sub-categories, all 7 data classes and both question types**. It began as a
domain-proportional stratified sample and was then extended towards the physical
infrastructure and crypto categories that are this benchmark's distinctive
content, giving 59 Financial / 51 Physical / 40 Crypto. `evaluate.py` runs end
to end on this subset; on the full split it builds every request but has no
image to attach for items outside it until the complete corpus is in place.

The complete evidence corpus (4,405 files, about 690 MiB) is at
https://huggingface.co/datasets/NeilZhong/AMMME. Its file layout mirrors this
repository's `data/` folder, so this one command completes it in place:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('NeilZhong/AMMME', repo_type='dataset', local_dir='data', allow_patterns=['evidence/*'])"
```

It needs `pip install huggingface_hub`. The evidence files already in this
repository are byte-identical to their copies in the corpus, so the command
leaves their content unchanged and adds the rest; `huggingface_hub` also writes
a small `data/.cache/` folder for its own bookkeeping.

`data/predictions/` covers **all** 3,185 items for all 11 models, so `analyze.py`
reproduces the published table in full without any API access.

---

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10 or newer. `analyze.py` and the notebook need only pandas, pyarrow
and Pillow; `evaluate.py` and `judge.py` additionally need `requests`.

---

## Reproducing the main results table

```bash
python analyze.py            # Overall block plus the three domain blocks
python analyze.py --check    # cell-by-cell check against the published table
```

`--check` compares every cell of all four blocks, and the item counts in each
block header, against the values printed in the paper. Its output, with the
per-model rows left out:

```
  Overall  2,468 MCQ / 717 SF   block size matches
  Physical  394 MCQ / 249 SF   block size matches
  Financial  1,731 MCQ / 369 SF   block size matches
  Crypto  343 MCQ / 99 SF   block size matches

  220/220 cells match the published table  (exact reproduction)
```

Scores are recomputed from the raw model outputs on every run; no cached
results table is read back.

**Coverage.** `analyze.py` reproduces the main results table in full: MCQ-Acc,
SF-EM, SF-LLMJ, `P_H`, AS and tokens per question, for all 11 models, across the
Overall block and the Physical / Financial / Crypto blocks, 220 cells in total. It is the representative
analysis, not the full set: the ablations, the scaling ladder, the failure
taxonomy and the human baseline reported in the paper are not re-derived here.
All of them use the same `metrics.py` scoring on the same kind of prediction
file, so they can be recomputed by pointing `score()` at the corresponding run.

### Metric definitions

| metric | definition |
| --- | --- |
| MCQ-Acc | exact set match of the predicted A–H letters against the key |
| `P_H` | share of selected letters not in the key; lower is better |
| SF-EM | short-form exact match after normalisation, with a ±1% numeric tolerance and a 5-word cap |
| SF-LLMJ | short-form verdict from the LLM judge |
| S_SF | `(SF-EM + SF-LLMJ) / 2`, falling back to SF-EM when an item has no verdict |
| AS | per-item mean: MCQ-Acc on MCQ items, S_SF on short-form items |

`python metrics.py` runs a small self-test of the parser and the scorers.

**Known parser limitation.** Letters are recovered from the final answer line
with a plain `\b([A-H])\b` match, which has no notion of negation: a line
reading `Final answer: B, not A` is read as the set `{A, B}`, so a model that
qualifies its answer is penalised. Over the released predictions this fires on
1 of 27,148 MCQ responses (0.004%). The parser is deliberately left as it is,
because changing it would move the published numbers.

---

## Running a model

**You need your own API key.** No credentials ship with this repository. Model
calls go through OpenRouter.

```bash
export OPENROUTER_API_KEY=sk-or-...      # macOS / Linux
setx OPENROUTER_API_KEY "sk-or-..."      # Windows, then open a new shell
```

Nothing is sent until you pass `--live`. The default is a dry run that builds
every request, resolves and encodes every image, and reports what would be sent.

```bash
python evaluate.py --list-models
python evaluate.py --model gpt-5.5 --split sample150             # dry run
python evaluate.py --model gpt-5.5 --split sample150 --live      # real calls
python evaluate.py --model gpt-5.5 --split full --live --limit 50
```

On the `full` split most items have no image until the complete corpus has been
downloaded. `--live` **refuses to start** in that case rather than sending them
as text: a text-only request is the paper's ablation setting, worth about 0.23
AS, so the run would look like a failure to reproduce when the only thing
missing is the picture. Use `--split sample150`, complete `data/evidence/` from
Hugging Face as shown above, or pass `--allow-missing-images` to send them
text-only deliberately. Each stored row records `n_images`, so a text-only
request stays identifiable afterwards.

`--list-models` prints the OpenRouter slug behind each name. Two are worth
noting: the paper's "Gemini 3.1 Pro" is the preview build
`google/gemini-3.1-pro-preview`, and "Qwen3-VL-4B" was served locally rather
than through OpenRouter, so it is absent from the list.

Results go to `results/<run>/`, cached per item, so an interrupted run resumes.
The prompts are the reasoned ("think step by step, then `Final answer:`")
variants used for the paper's main results; `metrics.py` reads only that final
line.

Then judge the short-form answers and score:

```bash
python judge.py --run sample150_gpt-5.5            # dry run
python judge.py --run sample150_gpt-5.5 --live
```

The judge is `google/gemini-3.5-flash` at temperature 0, the one used for every
SF-LLMJ number in the paper. Only short-form items are judged; MCQ items are
scored by exact set match and never reach the judge.

Costs are yours and depend on the route. A single-model pass over the 150-item
subset is a few hundred requests' worth of tokens; the full 3,185-item split is
about thirty times that.

---

## Viewing QA pairs

Open `qa_visualization.ipynb` and set `ROWS` to the row numbers you
want, as 0-based positions in `data/ammme_qa_3185.csv`:

```python
ROWS = [5, 6, 7, 8, 9, 10]      # shows rows 5 through 10
show_rows(ROWS)
```

Each item renders as a card with its evidence images, the question, the verified
answer and the four label axes. Rows whose images are not in `data/evidence/`
render their metadata with a note in place of the picture. The last cell shows
how to select by `qid` or by a filtered view instead.

---

## Notes and limitations

- The repository carries images for the 150-item subset, not the full corpus.
  Re-running inference over all 3,185 items needs the complete corpus from
  Hugging Face.
- `analyze.py` covers the main results table only; see *Coverage* above.
- Domain blocks are formed from the `domain` column, which records the primary
  asset type of each item's sub-category code, the grouping the paper uses in
  Figure 1 and in the dataset statistics table in the appendix of the extended
  version. Grouping by any other convention gives different block sizes and
  will not reproduce the published numbers.
- Prediction files record the model outputs as returned. Three `q_type` labels
  and ten answer strings were corrected after inference; the released benchmark
  table is authoritative, and the `q_type`, `domain`, `sub_category` and `gold`
  columns of the prediction files carry its values.
- The predictions parquet uses brotli compression, which pyarrow reads
  transparently.
- Evidence images are supplied at their source resolution. `evaluate.py` caps
  the long edge at 1,568 px before sending an image.
- Rationales and captions are internal annotation fields and are deliberately
  not part of the released table: a rationale states the answer, so feeding it
  to a model under evaluation would leak the label.

---

## Links

- Code: https://github.com/zhongyunshun/AMMME-Benchmark
- Dataset, with the complete evidence corpus: https://huggingface.co/datasets/NeilZhong/AMMME

---

## License

The code is released under the MIT License (`LICENSE`). AMMME's own content,
that is the questions, answers, labels and released model outputs, is released
under CC BY 4.0 (`LICENSE-DATA.md`). Third-party evidence files remain under
their source terms, which `DATASHEET.md` describes.

---

## Citation

```bibtex
@inproceedings{zhong2027ammme,
  title     = {AMMME: A Multimodal Benchmark for Asset-Management Reasoning across Financial, Physical, and Digital Assets},
  author    = {Zhong, Yunshun and Liu, Dingying and Wang, Haibo and Pang, Wei and Jiang, Tianen and Liu, Yuheng and Xu, Hao and Bian, Jenny and An, Zhenbin and Zhang, Chao and Jian, Xiangru},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
