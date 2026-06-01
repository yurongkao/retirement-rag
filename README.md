# Retirement Document RAG

A retrieval-augmented generation (RAG) system that answers plain-English
questions about retirement plan documents (401k SPDs, IRS publications)
with cited, grounded answers and compliance-aware confidence scoring.

Built as a portfolio project demonstrating senior-level LLM engineering
for a retirement solutions company context.

## What it does

The system takes a user's plain-English question, retrieves the most relevant passages from IRS Publication 590-B, IRS Publication 575, and a 401(k) Summary Plan Description using a hybrid dense-plus-sparse retrieval pipeline, and returns a grounded answer with inline citations pointing to the exact document, section, and page. Every answer is accompanied by a confidence score derived from the reranker's relevance signals, and a compliance warning is surfaced automatically when that score falls below the 45% threshold so users know when to seek a licensed advisor.

## Architecture

```
PDFs → pdfplumber parsing → 3 chunking strategies → ChromaDB + BM25
     → Reciprocal Rank Fusion → Cohere rerank → GPT-4o generation
     → cited answer + confidence score
```

**PDF parsing** uses pdfplumber with per-word font-size metadata to detect section headings. A multi-pass heading cleaner handles IRS PDF letter-spacing artifacts where individual characters land on separate vertical positions.

**Chunking** produces three independently indexed representations of the same source text: a fixed sliding window (400 tokens, 100-token overlap), a hierarchical strategy that respects section boundaries and sub-chunks only when a section exceeds 600 tokens, and a sentence-window strategy that embeds individual sentences but retrieves ±2 sentences of surrounding context.

**Hybrid retrieval** embeds the query with `text-embedding-3-small` and queries ChromaDB for the top-20 dense matches, then scores the full corpus with BM25 for the top-20 keyword matches. The two ranked lists are fused with Reciprocal Rank Fusion (k=60) before reranking.

**Cohere reranking** applies `rerank-english-v3.0` to the top-20 fused candidates, scoring each chunk's full context window against the query and returning the top 5.

**GPT-4o generation** receives the top-5 chunks as a grounded context block. A strict system prompt enforces inline citations in the format `[Source: document, section, page]` and instructs the model to respond with a fixed refusal phrase when the answer is not present in the provided documents.

## Chunking strategies compared

**Sliding window** splits the entire document into overlapping fixed-size windows regardless of section structure. It guarantees consistent chunk sizes and works well for questions whose answers span section boundaries, but it can split a single plan provision across two chunks.

**Hierarchical** uses detected section headings as primary split points and only sub-chunks a section when it exceeds 600 tokens. This keeps complete plan provisions together and aligns naturally with how SPD documents are structured.

**Sentence window** embeds a single sentence for dense retrieval precision but passes the ±2-sentence context window to the reranker and generator. This produces the most granular embeddings but the highest chunk count.

| Strategy        | Faithfulness | Answer Relevancy | Context Recall | Avg Score |
|-----------------|--------------|------------------|----------------|-----------|
| sliding         | 1.00         | 0.93             | 0.80           | 0.91      |
| hierarchical    | 1.00         | 1.00             | 0.93           | 0.98      |
| sentence_window | 0.90         | 1.00             | 0.80           | 0.90      |

Hierarchical won because section boundaries in SPD documents align naturally with hierarchical chunk boundaries, so complete plan provisions land in single chunks rather than being split across sentence-level embeddings. When a question asks about a specific dollar limit or vesting schedule, the entire relevant provision is present in one chunk and passes cleanly through the reranker to the generator.

## Key design decisions

**Hybrid retrieval with RRF fusion.** Pure dense vector search is excellent at semantic similarity but can miss exact regulatory terms — a query containing "Section 72(t)" may not surface chunks that use the phrase verbatim if the surrounding semantic context is thin. BM25 excels precisely where dense search is weakest: exact lexical matches on codes, dollar figures, and plan-specific terminology. Reciprocal Rank Fusion combines both ranked lists without requiring score normalization, giving a robust merged ranking that outperforms either method alone.

**Cohere reranking.** After RRF produces 20 candidates, a cross-encoder reranker scores each candidate in the context of the full query rather than through independent vector similarity. This step is disproportionately valuable for the sentence-window strategy, where the embedded unit is a single sentence but the reranker evaluates the full surrounding context window — effectively getting sentence-level retrieval precision with paragraph-level relevance scoring.

**Citation-enforcing system prompt.** The GPT-4o system prompt specifies an exact citation format and includes an explicit refusal instruction: when the answer is not present in the provided source documents, the model must respond with a fixed phrase directing the user to their plan administrator or a licensed financial advisor. This hard refusal is more reliable than asking the model to express uncertainty, because it produces a predictable string that the application can detect rather than a soft hedge that varies across responses.

**Confidence-based compliance warning.** The confidence score is the mean reranker relevance score of the top-3 retrieved chunks, clamped to [0, 1]. When this score falls below 0.45 the UI surfaces a warning that the answer is based on limited source matches and advises consulting a professional. The 0.45 threshold was chosen to catch queries where the top chunks are tangentially related but no chunk directly addresses the question — a common failure mode for highly specific regulatory questions not well covered in the indexed documents.

## Known limitations

Some IRS PDF decorative headings produce garbled section titles due to letter-spaced font rendering in pdfplumber, where individual characters land on separate vertical positions and are extracted as separate tokens (e.g. "BASIC PLAN INFORMATION" becomes "I. B P I" on one line and "ASIC LAN NFORMATION" on the next); a reconstruction step and corrections dictionary handle the most common cases but edge cases in other IRS publications may still produce unusual section labels. Scanned PDFs are not supported — all source documents must be text-based PDFs with an embedded text layer.

## Setup and running

```bash
git clone <your-repo-url>
cd retirement-rag
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add your OPENAI_API_KEY and COHERE_API_KEY

# Ingest documents
python src/ingest.py

# Build vector indexes
python src/retriever.py --strategy hierarchical --build

# Run evaluation
python src/eval.py

# Launch UI
streamlit run app.py
```

## Tech stack

| Layer        | Library                    |
|--------------|----------------------------|
| PDF parsing  | pdfplumber                 |
| Chunking     | custom (3 strategies)      |
| Vector store | ChromaDB                   |
| Embeddings   | text-embedding-3-small     |
| Sparse search| rank-bm25                  |
| Reranking    | Cohere rerank-english-v3.0 |
| Generation   | GPT-4o                     |
| Evaluation   | custom GPT-4o-mini scorer  |
| UI           | Streamlit                  |
