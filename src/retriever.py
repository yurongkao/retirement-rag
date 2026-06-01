"""Hybrid retrieval pipeline for retirement RAG.

Build a ChromaDB index:
    python src/retriever.py --strategy sliding --build

Run the smoke-test query:
    python src/retriever.py --strategy sliding
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import chromadb
import cohere
import openai
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
CHUNKS_DIR = DATA_DIR / "chunks"
CHROMA_DIR = DATA_DIR / "chroma"

EMBED_MODEL = "text-embedding-3-small"
RERANK_MODEL = "rerank-english-v3.0"
EMBED_BATCH_SIZE = 100
TOP_K = 20       # candidates from each of dense and BM25 before fusion
TOP_K_FUSED = 20 # RRF candidates passed to reranker
TOP_N_RERANK = 5 # final results returned
RRF_K = 60       # RRF constant per CLAUDE.md spec

CHUNK_FILES: dict[str, Path] = {
    "sliding": CHUNKS_DIR / "chunks_sliding.json",
    "hierarchical": CHUNKS_DIR / "chunks_hierarchical.json",
    "sentence_window": CHUNKS_DIR / "chunks_sentence_window.json",
}


# ---------------------------------------------------------------------------
# Client helpers
# ---------------------------------------------------------------------------

def _oai() -> openai.OpenAI:
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set — add it to .env")
    return openai.OpenAI(api_key=key)


def _cohere() -> cohere.ClientV2:
    key = os.environ.get("COHERE_API_KEY", "")
    if not key:
        raise RuntimeError("COHERE_API_KEY not set — add it to .env")
    return cohere.ClientV2(api_key=key)


def _chroma() -> chromadb.PersistentClient:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


# ---------------------------------------------------------------------------
# Chunk loading
# ---------------------------------------------------------------------------

def load_chunks(strategy: str) -> list[dict[str, Any]]:
    """Load chunks for the given strategy from /data/chunks/.

    Args:
        strategy: One of 'sliding', 'hierarchical', 'sentence_window'.
    Returns:
        List of chunk dicts.
    """
    path = CHUNK_FILES.get(strategy)
    if not path or not path.exists():
        raise FileNotFoundError(
            f"No chunk file for strategy '{strategy}'. Run src/ingest.py first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str], client: openai.OpenAI) -> list[list[float]]:
    """Embed strings with text-embedding-3-small, batched to respect API limits.

    Args:
        texts: Strings to embed.
        client: Authenticated OpenAI client.
    Returns:
        List of 1536-dim float vectors, in the same order as input.
    """
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(item.embedding for item in resp.data)
        if i + EMBED_BATCH_SIZE < len(texts):
            time.sleep(0.05)
    return vectors


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def build_index(strategy: str, force: bool = False) -> None:
    """Embed all chunks for a strategy and persist them in a ChromaDB collection.

    The collection is named after the strategy (e.g. 'sliding').  If the
    collection already contains the correct number of documents, the step is
    skipped unless *force* is True.

    Args:
        strategy: Chunking strategy name.
        force: Delete and recreate the collection even if it already exists.
    """
    chunks = load_chunks(strategy)
    client = _chroma()

    if force:
        try:
            client.delete_collection(strategy)
            print(f"Deleted existing '{strategy}' collection.")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=strategy,
        metadata={"hnsw:space": "cosine"},
    )

    existing = collection.count()
    if existing == len(chunks):
        print(f"Collection '{strategy}' already complete ({existing} docs). Use --force to rebuild.")
        return
    if existing > 0:
        print(f"Collection '{strategy}' is partial ({existing}/{len(chunks)}). Rebuilding.")
        client.delete_collection(strategy)
        collection = client.get_or_create_collection(
            name=strategy,
            metadata={"hnsw:space": "cosine"},
        )

    print(f"Embedding {len(chunks)} chunks for '{strategy}'...")
    oai = _oai()
    t0 = time.time()
    vectors = embed_texts([c["text"] for c in chunks], oai)
    print(f"  {len(vectors)} embeddings in {time.time() - t0:.1f}s")

    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "document_name": c["document_name"],
            "section_title": c["section_title"],
            "page_number": int(c["page_number"]),
            "strategy": c["strategy"],
            "token_count": int(c["token_count"]),
            # context_text stored here so retrieval can return the full window
            "context_text": c["context_text"],
        }
        for c in chunks
    ]

    batch = 500
    for i in range(0, len(chunks), batch):
        collection.add(
            ids=ids[i : i + batch],
            embeddings=vectors[i : i + batch],
            documents=documents[i : i + batch],
            metadatas=metadatas[i : i + batch],
        )
        total_batches = (len(chunks) - 1) // batch + 1
        print(f"  Stored batch {i // batch + 1}/{total_batches}")

    print(f"Done. Collection '{strategy}' has {collection.count()} documents.")


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _build_bm25(chunks: list[dict[str, Any]]) -> BM25Okapi:
    """Build an in-memory BM25Okapi index over chunk texts.

    Args:
        chunks: All chunks for the active strategy.
    Returns:
        Fitted BM25Okapi instance.
    """
    return BM25Okapi([_tokenize(c["text"]) for c in chunks])


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """Fuse ranked ID lists using RRF: score(d) = Σ 1/(k + rank(d)).

    Args:
        ranked_lists: Each inner list is chunk IDs ordered by descending relevance.
        k: Smoothing constant (60 per CLAUDE.md spec).
    Returns:
        (chunk_id, rrf_score) pairs sorted by descending score.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ---------------------------------------------------------------------------
# Retrieval pipeline
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    strategy: str,
    top_n: int = TOP_N_RERANK,
) -> list[dict[str, Any]]:
    """Run the full hybrid retrieval + rerank pipeline for a query.

    Steps:
    1. Embed query with text-embedding-3-small.
    2. Dense search ChromaDB collection → top 20 by cosine similarity.
    3. BM25 keyword search over all chunk texts → top 20.
    4. Fuse lists with Reciprocal Rank Fusion (k=60) → top 20.
    5. Cohere rerank-english-v3.0 over fused top 20 → top *top_n*.

    Args:
        query: Natural-language question.
        strategy: Chunking strategy name (must match a built collection).
        top_n: Number of results to return after reranking.
    Returns:
        List of chunk dicts each enriched with a 'relevance_score' field.
    """
    chunks = load_chunks(strategy)
    id_to_chunk: dict[str, dict[str, Any]] = {c["chunk_id"]: c for c in chunks}

    # Expand short queries to avoid broad matches on single/few-word lookups
    retrieval_query = (
        f"retirement plan {query}" if len(query.split()) < 4 else query
    )

    # --- Dense search ---------------------------------------------------------
    chroma_client = _chroma()
    collection = chroma_client.get_or_create_collection(
        name=strategy,
        metadata={"hnsw:space": "cosine"},
    )
    if collection.count() == 0:
        raise RuntimeError(
            f"Collection '{strategy}' is empty. "
            f"Run: python src/retriever.py --strategy {strategy} --build"
        )

    oai = _oai()
    query_vec = embed_texts([retrieval_query], oai)[0]

    dense_resp = collection.query(
        query_embeddings=[query_vec],
        n_results=min(TOP_K, collection.count()),
        include=["metadatas", "documents", "distances"],
    )
    dense_ids: list[str] = dense_resp["ids"][0]

    # --- BM25 search ----------------------------------------------------------
    bm25 = _build_bm25(chunks)
    bm25_scores_arr = bm25.get_scores(_tokenize(retrieval_query))
    top_bm25_idx = sorted(
        range(len(bm25_scores_arr)),
        key=lambda i: bm25_scores_arr[i],
        reverse=True,
    )[:TOP_K]
    bm25_ids: list[str] = [chunks[i]["chunk_id"] for i in top_bm25_idx]

    # --- RRF fusion -----------------------------------------------------------
    fused = reciprocal_rank_fusion([dense_ids, bm25_ids])
    fused_ids = [cid for cid, _ in fused[:TOP_K_FUSED] if cid in id_to_chunk]

    # --- Cohere rerank --------------------------------------------------------
    # Pass context_text to the reranker so sentence-window chunks are judged on
    # their full surrounding context, not just the single embedded sentence.
    rerank_docs = [id_to_chunk[cid]["context_text"] for cid in fused_ids]

    co = _cohere()
    rerank_resp = co.rerank(
        model=RERANK_MODEL,
        query=query,
        documents=rerank_docs,
        top_n=min(top_n, len(fused_ids)),
    )

    results: list[dict[str, Any]] = []
    for hit in rerank_resp.results:
        chunk = dict(id_to_chunk[fused_ids[hit.index]])
        chunk["relevance_score"] = hit.relevance_score
        results.append(chunk)

    return results


# ---------------------------------------------------------------------------
# Confidence score (used by generator and UI)
# ---------------------------------------------------------------------------

def compute_confidence(results: list[dict[str, Any]]) -> float:
    """Mean relevance score of the top-3 results, clamped to [0, 1].

    Args:
        results: Output of retrieve().
    Returns:
        Confidence value in [0.0, 1.0].
    """
    scores = [r["relevance_score"] for r in results[:3] if "relevance_score" in r]
    if not scores:
        return 0.0
    return max(0.0, min(1.0, sum(scores) / len(scores)))


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _smoke_test(strategy: str) -> None:
    query = "What is the penalty for early 401k withdrawal?"
    print(f"Query:    {repr(query)}")
    print(f"Strategy: {strategy}\n")

    t0 = time.time()
    results = retrieve(query, strategy)
    elapsed = time.time() - t0

    conf = compute_confidence(results)
    print(f"Confidence: {conf * 100:.1f}%   ({elapsed:.1f}s)\n")

    for i, r in enumerate(results[:3], 1):
        score = r.get("relevance_score", 0.0)
        print(
            f"[{i}] score={score:.4f}  |  {r['document_name']}  "
            f"p.{r['page_number']}  |  {r['section_title']}"
        )
        print(f"     {r['text'][:220].strip()}")
        print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Retirement RAG retriever")
    parser.add_argument(
        "--strategy",
        choices=list(CHUNK_FILES),
        default="sliding",
        help="Chunking strategy (default: sliding)",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Embed chunks and persist in ChromaDB",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force index rebuild even if collection already exists",
    )
    args = parser.parse_args()

    if args.build:
        build_index(args.strategy, force=args.force)
    else:
        _smoke_test(args.strategy)


if __name__ == "__main__":
    main()
