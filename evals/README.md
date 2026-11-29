# Retriever evals

Scope (Phase 1): evaluate ONLY the retriever, `legal_tools.retrieve()`, which is the same function the
chatbot's `search_legal_db` tool calls. No LLM is involved, only embeddings, so runs are cheap and repeatable.
Out of scope for now: agent query-writing, answer faithfulness, the verifier node.

## Files
| File | Purpose |
|---|---|
| `golden.jsonl` | 77 labelled questions (see schema). Tracked in git. |
| `check_db.py` | Read-only index sanity check (duplicates, per-source counts, sample chunks). |
| `validate_golden.py` | Checks every label against the real index. Run it after any re-ingest. |
| `retrieval_eval.py` | Runs the retriever on the golden set and writes `results/<time>_<tag>.json`. |
| `compare.py` | Diff two result files, including which individual queries changed rank. |
| `check_thresholds.py` + `thresholds.json` | Regression guard (floors start as `null` until you set them). |
| `ERRORS.md` | Template for the baseline error analysis. |

## Golden schema (one JSON object per line)
- `id`, `query`, `category` (exact_lookup, conceptual, scenario, multi_doc, numeric, negative), `split` (dev/test), `notes`
- `relevant`: list of `{source_name, page, anchor_text}`. `page` is the 1-based PDF page stored in index metadata.
  `anchor_text` (string or list of alternatives) must appear in the retrieved chunk for a strict hit.
  Empty list = the question is NOT answerable from the corpus (negative).
- `distractors` (optional): `{source_name, pages}` that are known traps (table-of-contents pages, or the
  stale Section 34/47/58 rupee limits that the 2021 Jurisdiction Rules replaced).

## Metrics
`hit@k`, `mrr`, `recall@k`, `ndcg@k` (strict: page + anchor). `loose_hit@k` (page only), `dup_rate`,
`distractor_first_rate`, and for negatives the best-distance gap and a suggested cutoff. Chroma scores are
distances: LOWER is closer.

## Workflow
```powershell
python evals/check_db.py                                   # 1. is the index sane?
python evals/validate_golden.py                            # 2. are the labels sane?
python evals/retrieval_eval.py --db legal_db --tag baseline          # 3. baseline on dev
$env:LEGAL_DB_DIR="legal_db_v2"; $env:REBUILD="1"; python ingest.py  # 4. build a variant index
python evals/retrieval_eval.py --db legal_db_v2 --tag v2
python evals/compare.py evals/results/<baseline>.json evals/results/<v2>.json
```
Tune on `--split dev`. Run `--split test` only for a final candidate. Change one variable per experiment.

## Corpus facts the labels depend on
- `Indian Contract Act 1872, Companies Act 2013 (key sections), DPDP Act 2023.pdf` contains ONLY the Contract Act.
  Companies Act and DPDP Act text is absent, so questions on them are labelled negative.
- `Consumer Protection (E-Commerce) Rules, 2020.pdf` is a Trilegal analysis note, not the Rules' own text.
- The Act's s34/s47/s58 still show the original 1 crore / 10 crore limits; the 2021 Jurisdiction Rules (50 lakh / 2 crore) supersede them.
- Contract Act pages 1-9 are the table of contents.
