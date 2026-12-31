# Mini-Clairic RAG

Domain vocabulary for Topic E.5: null-gated System-One reading over retrieved passages to prevent hallucination on unanswerable and retrieval-miss questions.

## Language

**System-One Reader**:
A single-pass question-answering model that grades retrieved passages and decides whether to abstain before committing to autoregressive answer generation.
_Avoid_: RAG wrapper, LLM judge

**Abstention Gate**:
The binary decision head predicting the probability that a query has no supported answer in the supplied passages.
_Avoid_: Refusal filter, rejection layer

**Early-Exit**:
Halting inference immediately after the **Abstention Gate** fires above threshold, returning no answer with zero generated tokens.
_Avoid_: Post-filtering, fast path

**Sample Bucket**:
One of the three evaluation and training regimes: `positive` (answerable with gold passage), `unanswerable_semantic` (topically close passage with no valid answer), and `retrieval_miss` (answerable query whose gold passage and answer strings were excluded).
_Avoid_: Split, class, category

**Chunk Relevance Target**:
A continuous score in `[0, 5]` assigned to each retrieved passage: `5.0` for a verified gold passage, `[0.5, 2.5]` for a same-article distractor, and `[0.0, 0.5]` for a cross-article distractor.
_Avoid_: Rank label, binary relevance

**Truncated HL-Gauss**:
A discretized probability distribution over `[0, 5]` formed by integrating a Gaussian kernel truncated to the interval boundaries so bin masses always sum to `1`.
_Avoid_: Soft label, histogram regression

**Forced Hallucination**:
A non-null answer emitted on an unanswerable or retrieval-miss sample when structural constraints forbid abstention.
_Avoid_: False positive, syntax error

**Evidence Span**:
The exact sentence inside the gold passage that contains the verified answer substring.
_Avoid_: Citation, snippet, window

**Span Grounding**:
Verifying that a predicted **Evidence Span** appears verbatim as a substring inside one of the supplied passages, yielding exact character offsets.
_Avoid_: Quote matching, attribution check

**Bayes-Optimal Abstention Threshold**:
The calibrated probability cutoff minimizing asymmetric expected risk between **Forced Hallucination** and false abstention, fitted strictly on the validation split.
_Avoid_: Tuning cutoff, default 0.5
