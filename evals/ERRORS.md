# Baseline error analysis (fill in after your first `retrieval_eval.py` run)

Run: `python evals/retrieval_eval.py --db legal_db --tag baseline`
Result file: `evals/results/<...>_baseline.json`

For each strict miss, write one line with the bucket that explains it. Fix the biggest bucket first.

## Buckets
- **wrong_label**: the golden label is wrong. Fix `golden.jsonl`, not the retriever.
- **vocab_gap**: user wording differs from statute wording (offer vs proposal, refund vs return of price).
- **chunk_split**: the answer sits across a chunk boundary (also check validate_golden warnings).
- **section_number**: query names a section number and embeddings ignore it (hybrid/BM25 candidate).
- **duplicates**: the same chunk fills several top-k slots (check `dup_rate`; re-ingest with REBUILD=1).
- **toc_noise**: Contract Act table-of-contents pages (p.1-9) outrank the real section.
- **stale_vs_current**: Act s34/47/58 (1 crore / 10 crore) outranks the 2021 Rules (see `distractor_first_rate`).
- **wrong_doc**: right topic, wrong source.
- **multi_hop**: needs two sources and only one was retrieved (compare `recall@k` with `hit@k`).

## Misses
| id | bucket | note |
|----|--------|------|
|    |        |      |

## Bucket counts
| bucket | count |
|--------|-------|

## Negatives
Best distance for negatives vs positives (from the run's "Best distance cutoff" line):
- positives top-1 distance (typical): 
- negatives top-1 distance (typical): 
- Is a threshold viable? 

## Decision
First experiment to run, and why:
