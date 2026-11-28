# Search System Evaluation Report

## Dataset and method

The collection is the user's existing 30-line JSONL dataset, *Engineering Mechanics I - Chapter 2: Force Systems*. It covers force definitions and classification, vector addition and resolution, moments and couples, and 3D force systems. The implementation leaves `data/chapter2.jsonl` unchanged and validates its 30 unique IDs and the fields `id`, `topic`, `dimension`, and `text`.

Twelve evaluation queries are listed with their relevance labels in `data/queries.jsonl`, before any evaluation results are produced. They cover exact terminology, paraphrased wording, technical terminology, and ambiguity. Every approach uses the same documents, query strings, and labels. Document topics are prepended to their text as search context; their original text remains unchanged.

Keyword retrieval uses scikit-learn TF-IDF with unigrams and bigrams followed by cosine similarity. Semantic retrieval uses the pretrained `sentence-transformers/all-MiniLM-L6-v2` model; normalized document and query embeddings are compared by dot product (cosine similarity). Hybrid retrieval min-max normalizes each method's scores within each query and gives the two methods equal weight.

## Task 3 - Retrieval evaluation

| System | Hit Rate@3 | MRR@3 |
|---|---:|---:|
| TF-IDF keyword | 0.917 (11/12) | 0.917 |
| Semantic | 0.917 (11/12) | 0.736 |
| Hybrid (50/50) | 0.917 (11/12) | 0.875 |

These are measured outputs from `python run_experiments.py`, with `all-MiniLM-L6-v2`. All systems retrieve at least one labeled relevant document for 11 of 12 queries. TF-IDF ranks the first relevant document at rank 1 for 11 queries and misses one, producing MRR 11/12. Semantic search also misses one, but ranks several first relevant documents lower, which reduces MRR. Hybrid keeps the same hit rate and improves over semantic MRR, but is still below TF-IDF. The per-query lists and scores are in `results/evaluation.json` and `results/rankings.csv`.

## Task 4 - Failure analysis

### Case 1: paraphrase with a lexical and embedding gap (q05)

- **Query:** “How can I find the turning effect of a push around a hinge?”
- **Expected:** `doc_18` (moment of a force about a point) and `doc_19` (moment arm concept).
- **Actual TF-IDF top three:** `doc_02` (0.112), `doc_03` (0.107), `doc_14` (0.078). No relevant document appears.
- **Actual semantic top three:** `doc_20` (0.258), `doc_16` (0.254), `doc_30` (0.222). No relevant document appears.
- **Actual hybrid top three:** `doc_02` (0.920), `doc_03` (0.770), `doc_24` (0.712). No relevant document appears.
- **Why:** The collection describes the “moment” and “rotational tendency” of a force; the query uses “turning effect” and “hinge.” TF-IDF has little useful term overlap, while the small embedding model associates the wording with other rotation-related or force documents. Score blending cannot fix a relevant result that neither ranking places high enough.
- **Practical fix:** Add a domain synonym map for query expansion (for example, “turning effect” to “moment” and “hinge” to “point or axis of rotation”), then evaluate it against the same frozen queries. A cross-encoder reranker could also help after retrieving a wider candidate set.

### Case 2: closely related force-system concepts compete (q12)

- **Query:** “How do nonconcurrent forces in one plane get reduced to a resultant and a couple?”
- **Expected:** `doc_12` (general coplanar force systems) and `doc_26` (simplifying force and couple systems).
- **Actual semantic top three:** `doc_23` (force couples, 0.620), `doc_10` (coplanar parallel forces, 0.602), `doc_26` (0.589); the first relevant result is rank 3.
- **Why:** The query combines several closely connected statics concepts (“forces,” “plane,” “couple”). The embedding ranks conceptually related definitions above the document about reducing a system, even though it does find the answer within the cutoff.
- **Practical fix:** Use the keyword signal or a small technical-term query expansion for “nonconcurrent,” “general coplanar,” and “simplifying”; optionally rerank a larger candidate set using query-document cross-encoder relevance.

## Task 5 - Hybrid improvement experiment

The experiment blends normalized TF-IDF and semantic scores at equal weight. It uses the exact same 12 queries and labels as the baselines.

| System | Hit Rate@3 | MRR@3 |
|---|---:|---:|
| TF-IDF | 0.917 | 0.917 |
| Semantic | 0.917 | 0.736 |
| Hybrid | 0.917 | 0.875 |

Hybrid improves MRR by 0.139 over semantic search, while leaving Hit Rate@3 unchanged. It does **not** improve on TF-IDF: MRR falls by 0.042, and Hit Rate@3 stays tied. The hybrid still misses q05. This small experiment suggests the lexical signal can help reorder semantic results, but an equal blend can also dilute a strong exact match. Per-query min-max scaling is simple, but it is sensitive to outlier scores and does not calibrate confidence across queries. A larger labeled query set and validation-selected weights or reciprocal-rank fusion would be sensible next experiments; they were not tested here.

## Conclusion

On this short collection and fixed query set, TF-IDF is the strongest measured system by MRR, while semantic search handles some paraphrases but fails on at least one domain-specific wording gap. The hybrid brings semantic MRR closer to the keyword baseline but does not surpass it. These results should be read as an inspectable class project experiment, not a general claim that one retrieval approach is best. The exact results can be regenerated with `python run_experiments.py`.

## Presentation outline (10-15 minutes) and Q&A

1. **Purpose and search problem (1 minute):** Why phrase mismatch makes retrieval difficult.
2. **The collection (1 minute):** 30 existing force-systems documents; fields, IDs, and topic coverage.
3. **The two baselines (3 minutes):** TF-IDF term weighting and cosine ranking; semantic embeddings and normalized dot product.
4. **Evaluation design (2 minutes):** 12 fixed queries, exact/paraphrased/technical/ambiguous types, labels set before scoring, and definitions of Hit Rate@3 and MRR@3.
5. **Results (2 minutes):** Comparison table and what equal hit rate but different MRR means.
6. **Failure cases (2 minutes):** q05 paraphrase miss and q12 related-concept competition; show actual top results.
7. **Hybrid experiment and takeaway (1-2 minutes):** Equal score blend, result relative to both baselines, and trade-offs.
8. **Reproduction and Q&A (1-3 minutes):** `python run_experiments.py`; discuss labels, model choice, scaling, dataset size, and next tests.

### Likely Q&A points

- **Why did TF-IDF win here?** Most labels use close technical terminology, which rewards exact vocabulary overlap; the collection and query set are also small.
- **Why use embeddings at all?** They capture related wording in some queries, though this model missed the “turning effect” case.
- **What does MRR add?** It distinguishes systems that both hit the top three but place the first useful item at different ranks.
- **Why did hybrid not win?** A 50/50 normalized blend can dilute strong lexical matches; the single paraphrase miss was shared by all methods.
- **What should be tried next?** Add and label more queries, then test domain-specific query expansion or a reranker without changing the document collection.
