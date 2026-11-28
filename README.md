# Semantic Search System
## For Engineering Mechanics I: Chapter 2 Search

A small, reproducible comparison of keyword, semantic, and hybrid retrieval on the supplied **30-document** Engineering Mechanics I - Chapter 2: Force Systems collection. The original documents remain in `data/chapter2.jsonl` with their IDs and text intact. The test queries and relevance labels are in `data/queries.jsonl`.

## What the project does

1. Loads and validates the 30 JSONL documents. It checks required fields and unique IDs without rewriting the source data.
2. Fits a TF-IDF vectorizer to each document's topic plus original text. It turns a query into the same TF-IDF space and ranks documents by cosine similarity.
3. Encodes those same document strings with `sentence-transformers/all-MiniLM-L6-v2` once. Each query is encoded with that model too; normalized vectors are compared by dot product, equivalent to cosine similarity.
4. Runs the same 12 queries and fixed relevant-document IDs through all systems. Hit Rate@3 counts queries with a relevant item in the top three; MRR@3 gives each query the reciprocal rank of its first relevant item (or zero if there is none).
5. Runs the hybrid experiment: min-max normalizes each method's scores within each query, then averages the two lists equally. The weights are fixed at 50% keyword and 50% semantic.
6. Writes metric and per-query ranking records to `results/`.

## Setup

Use Python 3.10 or newer. From this project directory, create and activate a virtual environment, then install the listed dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On the first run, `sentence-transformers` downloads the pretrained model `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face if it is not already cached. That model download is separate from the dataset: the project uses only the 30 supplied documents for retrieval and does not download or substitute any documents.

## Reproduce the evaluation

From the project folder, run:

```powershell
python run_experiments.py
```

The command prints a comparison table. It also creates or replaces:

- `results/evaluation.json` - model name, metric summary, and each query's ranked top three, scores, and reciprocal rank.
- `results/rankings.csv` - one row per query per system, suitable for filtering in a spreadsheet.

`data/queries.jsonl` contains the query text and relevance labels before evaluation; do not derive or change labels from a system's results. The labels reflect the document IDs that answer each query, including more than one valid ID where appropriate.

## Walkthrough of the code

- `src/data.py`: reads JSONL records and checks counts, required fields, duplicate IDs, and relevance-label IDs.
- `src/search.py`: builds both document representations and exposes `keyword`, `semantic`, and `hybrid` top-k search methods.
- `src/evaluation.py`: computes the two top-three metrics and retains each ranked list.
- `run_experiments.py`: runs each method on exactly the same queries, prints the table, and saves JSON and CSV logs.
- `REPORT.md`: summarizes the dataset, measured results, failure examples, improvement experiment, and a timed presentation outline.

## Notes on interpreting the results

This is a learning experiment, not a broad benchmark: it has 30 short documents and 12 hand-labeled queries. Similarity scores are useful for ranking within one method; their scales differ between methods. The hybrid experiment normalizes scores per query to make a simple blend possible, but this can make a weak difference in scores appear large. The fixed query labels and full rankings are included so the experiment can be inspected and repeated.
