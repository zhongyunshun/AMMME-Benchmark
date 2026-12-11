# Datasheet for AMMME

Following the datasheet-for-datasets template of
[Gebru et al., 2021](https://dl.acm.org/doi/10.1145/3458723).

**Authors.** Yunshun Zhong\*, Dingying Liu\*, Haibo Wang\*, Wei Pang, Tianen
Jiang, Yuheng Liu, Hao Xu, Jenny Bian, Zhenbin An, Chao Zhang and Xiangru Jian
(corresponding author). \* Equal contribution.

**Affiliations.** University of Toronto (Zhong, D. Liu, Jiang, Y. Liu, Bian,
An), University of Waterloo (Wang, Pang, Zhang, Jian), University of Sydney
(Xu).

**Contact.** The issue tracker of the code repository,
https://github.com/zhongyunshun/AMMME-Benchmark/issues.

**Citation.**

```bibtex
@inproceedings{zhong2027ammme,
  title     = {AMMME: A Multimodal Benchmark for Asset-Management Reasoning across Financial, Physical, and Digital Assets},
  author    = {Zhong, Yunshun and Liu, Dingying and Wang, Haibo and Pang, Wei and Jiang, Tianen and Liu, Yuheng and Xu, Hao and Bian, Jenny and An, Zhenbin and Zhang, Chao and Jian, Xiangru},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

## Motivation

**Why was the dataset created?** To evaluate multimodal LLMs on grounded,
cross-modal reasoning over asset-management evidence: physical-infrastructure
imagery, financial charts and tables, report pages, and digital-asset time
series. Existing finance benchmarks concentrate on equities and text; AMMME adds
physical-asset imagery as evidence central to valuation, mixed-modality items,
and a hard-distractor construction protocol.

**Intended use.** Evaluation only. AMMME is **not** a training set. Using any
item for training is out of scope; we encourage a hash-based contamination check
before training on any corpus that might overlap it.

---

## Composition

**Instances.** One row per question. The released table carries nine columns:

| column | meaning |
| --- | --- |
| `qid` | stable item id |
| `domain` | Financial / Physical / Crypto |
| `sub_category` | one of 18 codes |
| `q_type` | `multiple_choice` or `short_form` |
| `data_class` | evidence carrier, 7 classes |
| `task_tag` | dominant reasoning type, 5 classes |
| `question` | question stem; for MCQ the options are part of the stem |
| `answer` | verified answer; MCQ answers are comma-separated letters |
| `evidence_paths` | ` ; `-separated evidence files as `./name` |

**Size.** 3,185 verified items.

| split | count | share |
| --- | ---: | ---: |
| multiple choice (4-8 options, A-H) | 2,468 | 77.5% |
| short-form text | 717 | 22.5% |

| domain | count | share |
| --- | ---: | ---: |
| Financial | 2,100 | 65.9% |
| Physical | 643 | 20.2% |
| Crypto | 442 | 13.9% |

An item is assigned to a domain by the primary asset type of its sub-category
code, which is the grouping used throughout the paper.

**Evidence carriers (7).** time-series plots 945, real-world imagery 608, tables
576, composite reports 434, charts 372, long-context composite reports 201,
diagrams 49. The long-context class spans 3-14 report pages per item (median 5).

**Reasoning types (5).** Complex Quantitative Reasoning 1,316, Multi-Step &
Integrative Analysis 1,005, Decision Support 312, Perception & Extraction 281,
Trend & Pattern Interpretation 271.

**Evidence files.** 4,405 distinct files, about 690 MiB, referenced 4,809 times.
Every item has at least one.

**Not released.** Two annotation fields are deliberately withheld. The
per-item **rationale** states the answer, so releasing it alongside the question
would leak the label to any model evaluated on the benchmark. The **caption** is
provenance text that was never shown to a model during evaluation and is not
needed to reproduce a run.

**Languages.** English.

---

## Collection process

**Sources.**

| stream | source |
| --- | --- |
| equity fundamentals | SEC EDGAR XBRL company facts |
| equity fundamentals and prices | Nasdaq Data Link, SHARADAR SF1 and SEP |
| digital-asset markets | Binance public klines, 60 USDT-quoted pairs |
| report pages | IMF Global Financial Stability Report, JPM and BlackRock research |
| physical-asset imagery | Wikimedia Commons, NWPU-RESISC45, AID, Kaggle Airbnb duplicate-image-detection, regional infrastructure-agency portals |

**Item generation.** Items were produced by a rotating pool of frontier
multimodal models from five families (Llama, Claude, GPT, Qwen, Gemini). No
single generator accounts for more than 17.5% of the corpus, and no model was
used to judge items it generated.

**Distractor construction.** A two-step *all-correct-then-perturb* procedure: a
generator writes an MCQ in which every option is a correct conclusion, then a
subset is perturbed into distractors, numerically by revising values while
preserving formatting, or narratively by a higher-temperature call instructed to
introduce a plausible but wrong conclusion. Because every distractor derives
from an originally correct option, it stays stylistically indistinguishable from
the key.

**Quality gate.** Each candidate was shown to three evaluator models. Items
solved by all three were quarantined as too easy; items missed by all three
after one regeneration were dropped.

**Human verification.** A 12-person calibrated team reviewed every item across
three rounds, checking clarity, reformulating ambiguous stems, and verifying for
each available option whether the answer key labels it correctly. A randomised
5% of the workload was overlapped across annotators as a reliability check, and
each round closed with a reconciliation pass over answers, rationales and
category labels.

---

## Preprocessing, cleaning and labelling

- Rows the annotators flagged as problematic were dropped before release, as
  were rows with an empty answer; duplicate questions sharing both normalised
  text and image set were collapsed to one.
- Evidence images are supplied at their source resolution. Evaluation code caps
  the long edge at 1,568 px before sending an image to a model.
- Evidence lives in one flat folder and `evidence_paths` names files as
  `./name`. The corpus originally spanned seven directory trees and 93 basenames
  occurred in more than one: 58 groups were byte-identical and were merged, and
  35 groups held different images sharing a name and were disambiguated with
  their source folder. No file was overwritten.
- XMP, IPTC and PNG text metadata were stripped from every evidence file: one
  image carried a third party's name and account identifiers. EXIF `Artist` and
  `Copyright` tags were kept, because they are the attribution required by the
  CC-BY material. GPS coordinates were removed from four photographs.

---

## Uses

**Intended.** Zero-shot or few-shot evaluation of multimodal LLMs on
asset-management reasoning.

**Not appropriate.** Training. Medical or safety-critical decisions.
Production deployment without domain-expert review. Treating the headline score
as a leaderboard number without the per-domain and per-reasoning-type
breakdowns.

---

## Distribution

**Format.** A single CSV of 3,185 rows plus a flat evidence folder. The code
repository, https://github.com/zhongyunshun/AMMME-Benchmark, carries the full table, model
predictions for all 11 evaluated models, and evidence for a 150-item demo
subset. The complete data, including the full evidence corpus of 4,405 files
(about 690 MiB), is on Hugging Face at
https://huggingface.co/datasets/NeilZhong/AMMME.

**Licensing.** The code is released under the MIT License. AMMME's own content,
that is the questions, answers, labels and released model outputs, is released
under CC BY 4.0 (`LICENSE-DATA.md`). Third-party evidence files remain under
their source terms, set out below, and are redistributed for research
evaluation.

Source licences are heterogeneous and are not asserted in bulk.
SEC EDGAR and US government open-data portals are public domain. Wikimedia
Commons and Zenodo items carry per-file licences (public domain, CC-BY or
CC-BY-SA) whose attribution tags are preserved in the released files. RESISC and
AID imagery are used under their research-use terms. Exchange market data
(Binance) are released only as derived artifacts, rendered charts and tables and
computed statistics, never as raw price feeds. Report-page renders from
commercially licensed research remain subject to their publishers' terms.

---

## Maintenance

**Versioning.** This release is the evaluated corpus of 3,185 items reported in
the paper. It is maintained by the authors. Errata and removal requests go
through the issue tracker of the code repository,
https://github.com/zhongyunshun/AMMME-Benchmark/issues.

---

## Known limitations

- **Generator bias.** The model families that generated items are also among
  those evaluated, and co-adaptation within a family cannot be fully controlled
  for.
- **Contamination.** The training data of closed frontier models cannot be
  audited, so exposure to the public source material cannot be ruled out.
- **Coverage.** Sub-category coverage is uneven by construction: the largest
  code holds 507 items and the smallest 24.
- **Scoring conventions.** Short-form exact match caps the extracted answer at
  five words, so two items whose answer is a six-token letter list cannot score
  1 under that metric; the LLM judge still credits them. The MCQ over-selection
  rate `P_H` scores 0 when no letter could be parsed, so a model that fails to
  answer is not penalised on that column, although it is scored wrong on
  accuracy. The evaluation code documents both.
- **Language.** English only.

---

## Ethics and intended use

- The benchmark evaluates capability, not deployment readiness. A high score
  does not imply fitness for production financial decisions.
- Physical-infrastructure imagery comes from public repositories. No personal
  data about the annotators or any individual is included, and third-party
  metadata identifying photographers' accounts was removed.
- Financial data comes from public filings and exchanges. Pricing data is
  delayed and is not suitable for trading.
