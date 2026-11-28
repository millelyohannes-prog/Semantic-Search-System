# Search System Evaluation Report

## Dataset and method

The collection is my custom mechanics note from my university coursework as a 30-line JSONL dataset, *Engineering Mechanics I - Chapter 2: Force Systems*. It covers force definitions and classification, vector addition and resolution, moments and couples, and 3D force systems. 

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


