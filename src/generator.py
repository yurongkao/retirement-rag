"""Answer generator for retirement RAG.

Assembles a grounded context block from retrieved chunks, calls GPT-4o, and
returns a structured response with citations and a confidence score.

Standalone test:
    python src/generator.py
"""
from __future__ import annotations

import os
from typing import Any

import openai
from dotenv import load_dotenv

load_dotenv()

LOW_CONFIDENCE_THRESHOLD = 0.45

_SYSTEM_TEMPLATE = """\
You are a retirement plan document assistant. Your job is to answer questions \
accurately using ONLY the provided source documents below. You are not a \
financial advisor and must not give financial advice or recommendations.

Rules you must follow without exception:
1. Base every factual claim solely on the provided source documents.
   After each claim, cite its source in this exact format:
   [Source: {{document_name}}, {{section_title}}, p.{{page_number}}]
2. If the answer is not found in the provided documents, respond with exactly:
   "I cannot find a clear answer to this question in the provided plan \
documents. Please consult your plan administrator or a licensed financial \
advisor."
3. Never speculate, extrapolate, or use knowledge from outside the documents.
4. Never give a personal recommendation (e.g. "you should", "I recommend").
5. Use plain English. Define any technical term the first time you use it.
6. Be concise — 3 to 5 sentences for simple questions. Use a short bulleted \
list only if the question asks for multiple distinct items.

Source documents:
{context_block}"""

_LOW_CONF_DISCLAIMER = (
    "\n\n⚠️ Note: This answer is based on limited source matches. "
    "Please consult your plan administrator or a licensed financial advisor "
    "before making any decisions."
)


# ---------------------------------------------------------------------------
# Context assembly
# ---------------------------------------------------------------------------

def assemble_context(chunks: list[dict[str, Any]]) -> str:
    """Build the context block from retrieved chunks with section deduplication.

    For the first chunk from each unique (document_name, section_title) pair,
    the full context_text is used.  Subsequent chunks from the same section
    contribute only their text field to add precision without repetition.
    Blocks are separated by '\\n\\n---\\n\\n'.

    Args:
        chunks: Retrieved chunks in descending reranker-score order.
    Returns:
        Formatted context string ready for the system prompt.
    """
    seen_sections: set[tuple[str, str]] = set()
    parts: list[str] = []

    for chunk in chunks:
        doc = chunk["document_name"]
        section = chunk["section_title"]
        page = chunk["page_number"]
        header = f"SOURCE: {doc} | SECTION: {section} | Page {page}"
        section_key = (doc, section)

        if section_key not in seen_sections:
            body = chunk["context_text"]
            seen_sections.add(section_key)
        else:
            body = chunk["text"]

        parts.append(f"{header}\n{body}")

    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

def compute_confidence(chunks: list[dict[str, Any]]) -> float:
    """Mean reranker score of the top-3 chunks, clamped to [0, 1].

    Args:
        chunks: Retrieved chunks with 'relevance_score' field.
    Returns:
        Confidence rounded to 4 decimal places.
    """
    scores = [c["relevance_score"] for c in chunks[:3] if "relevance_score" in c]
    if not scores:
        return 0.0
    raw = sum(scores) / len(scores)
    return round(max(0.0, min(1.0, raw)), 4)


# ---------------------------------------------------------------------------
# Sources list
# ---------------------------------------------------------------------------

def extract_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicated list of (document_name, section_title, page_number) dicts.

    Preserves the order chunks were encountered; deduplicates on all three
    fields combined.

    Args:
        chunks: Retrieved chunks.
    Returns:
        List of source dicts with keys document_name, section_title, page_number.
    """
    seen: set[tuple[str, str, int]] = set()
    sources: list[dict[str, Any]] = []
    for c in chunks:
        key = (c["document_name"], c["section_title"], int(c["page_number"]))
        if key not in seen:
            seen.add(key)
            sources.append(
                {
                    "document_name": c["document_name"],
                    "section_title": c["section_title"],
                    "page_number": int(c["page_number"]),
                }
            )
    return sources


# ---------------------------------------------------------------------------
# Main generate function
# ---------------------------------------------------------------------------

def generate(
    query: str,
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate a grounded answer from retrieved chunks using GPT-4o.

    Args:
        query: The user's natural-language question.
        chunks: Top retrieved chunks, each containing at minimum:
            text, context_text, document_name, section_title,
            page_number, relevance_score.
    Returns:
        Dict with keys:
            answer       (str)   full answer text, disclaimer appended if low-confidence
            confidence   (float) mean top-3 reranker score, clamped [0,1]
            sources      (list)  deduplicated source dicts
            low_confidence (bool) True if confidence < LOW_CONFIDENCE_THRESHOLD
    """
    context_block = assemble_context(chunks)
    confidence = compute_confidence(chunks)
    sources = extract_sources(chunks)

    system_prompt = _SYSTEM_TEMPLATE.format(context_block=context_block)

    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set — add it to .env")
    client = openai.OpenAI(api_key=key)

    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=0,
        max_tokens=600,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
    )

    answer = response.choices[0].message.content.strip()
    low_confidence = confidence < LOW_CONFIDENCE_THRESHOLD

    if low_confidence:
        answer += _LOW_CONF_DISCLAIMER

    return {
        "answer": answer,
        "confidence": confidence,
        "sources": sources,
        "low_confidence": low_confidence,
    }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from retriever import retrieve

    query = "What is the penalty for early 401k withdrawal?"
    print(f"Query: {query!r}")
    print(f"Strategy: sentence_window\n")

    chunks = retrieve(query, "sentence_window", top_n=5)
    result = generate(query, chunks)

    print("=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(result["answer"])

    print("\n" + "=" * 70)
    print("METADATA")
    print("=" * 70)
    print(f"confidence    : {result['confidence']} ({result['confidence']*100:.1f}%)")
    print(f"low_confidence: {result['low_confidence']}")
    print(f"sources ({len(result['sources'])}):")
    for s in result["sources"]:
        print(f"  - {s['document_name']} | {s['section_title']} | p.{s['page_number']}")
