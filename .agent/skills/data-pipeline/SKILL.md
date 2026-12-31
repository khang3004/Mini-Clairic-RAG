---
name: data-pipeline
description: Autonomous SQuAD 2.0 download, leak-free Group Split, Hybrid BM25+FAISS Retrieval, 3-bucket RAG synthesis, continuous relevance scoring for HL-Gauss, and exact character span verification.
---

# Skill: Data Pipeline & Anti-Leakage Engineering

## Step 1: Automated Download & Group Splitting

- Load `rajpurkar/squad_v2` via Hugging Face `datasets`.
- **Test set:** Use official `validation` split (optionally stratified-subsampled by `title` to `test_size` in config; default `2500` in full config, `50` in smoke test).
- **Train / Val split:** Apply `sklearn.model_selection.GroupShuffleSplit` on the official `train` split grouped by `title` (90% Train / 10% Val).
- Assert strictly:
  - `set(train_titles).isdisjoint(set(val_titles))`
  - `set(train_titles).isdisjoint(set(test_titles))`
  - `set(val_titles).isdisjoint(set(test_titles))`

## Step 2: Corpus Chunking & Hybrid Retriever (`src/retrieval/hybrid_retriever.py`)

- Extract unique contexts per split (NEVER index test passages into train retriever, or index strictly within each split's corpus so retrieval mirrors realistic deployment without cross-split contamination).
- Normalize text with Unicode NFKC and collapse repeated whitespace.
- Build a two-stage Hybrid Retriever:
  1. **Sparse:** `BM25Okapi` (`rank_bm25`) with lowercased alphanumeric tokenization.
  2. **Dense:** `sentence-transformers` with `BAAI/bge-small-en-v1.5` (L2-normalized embeddings) indexed in `faiss.IndexFlatIP`.
  3. **Fusion:** Reciprocal Rank Fusion:
     $$
     \text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{BM25}}(d)} + \frac{1}{60 + \text{rank}_{\text{Dense}}(d)}
     $$
- Cache FAISS index + BM25 pickle under `data/processed/retrieval_index/` for instant reloads.

## Step 3: 3-Bucket RAG Dataset Synthesis (50% / 30% / 20%)

For each split, construct samples with exactly **Top-3 chunks** (`chunks = [c1, c2, c3]`), balancing across three regimes:

1. **Bucket 1 — Positive (50%):** Answerable SQuAD 2.0 question. Inject the verified Gold Chunk + top-2 non-gold distractor chunks from Hybrid Retriever. Shuffle chunk order deterministically (seeded) so the model does not overfit to rank-1 position.
   - Verify exact span grounding: `gold_chunk[char_start:char_end] == gold_answer`. Re-align via exact substring match if Unicode normalization shifted offsets; drop sample if unalignable.
   - Labels: `is_null = 0`, `answer = gold_answer`, `evidence_span = gold_sentence_or_window`, `gold_chunk_idx`, `char_start`, `char_end`.
2. **Bucket 2 — Semantic Unanswerable (30%):** Original SQuAD 2.0 `is_impossible == True` question. Retrieve top-3 chunks including its original confusing paragraph (high lexical overlap, no valid answer).
   - Labels: `is_null = 1`, `answer = None`, `evidence_span = None`, `bucket = "unanswerable_semantic"`.
3. **Bucket 3 — Retrieval-Miss Negative (20%):** Take an answerable SQuAD 2.0 question, **explicitly exclude** its gold paragraph (and any chunk containing the exact gold answer string), and keep top-3 hard distractors from Hybrid Retriever.
   - Labels: `is_null = 1`, `answer = None`, `evidence_span = None`, `bucket = "retrieval_miss"`.
   - Purpose: Teaches the model parametric suppression (never answer from pretraining memory if context lacks evidence).

## Step 4: Deterministic Continuous Relevance Target for HL-Gauss ($y_k \in [0, 5]$)

For every chunk $c_k$ ($k \in \{1, 2, 3\}$) in a sample, compute continuous target $y_k \in [0.0, 5.0]$ using cosine similarity $s_k = \operatorname{clip}(\cos(\mathbf{e}_q, \mathbf{e}_{c_k}), 0, 1)$:

- If $c_k$ is the verified Gold Chunk (`is_null == 0` and `k == gold_chunk_idx`): $y_k = 5.0$.
- Else if $c_k$ belongs to the **same `article_title`** as the question (hard semantic distractor): $y_k = 0.5 + 2.0 \cdot s_k \in [0.5, 2.5]$.
- Else (cross-article distractor): $y_k = 0.5 \cdot s_k \in [0.0, 0.5]$.

Save clean JSONL files (`train.jsonl`, `val.jsonl`, `test.jsonl`) plus `data/processed/eda_stats.json` containing bucket counts, length distributions, and leakage assertions.
