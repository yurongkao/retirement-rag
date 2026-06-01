"""Evaluation harness for the retirement RAG pipeline.

Implements faithfulness, answer relevancy, and context recall manually using
gpt-4o-mini prompts — no ragas dependency. Evaluates all three chunking
strategies against eval/ground_truth.json and writes eval/results.json.

Usage:
    python src/eval.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from generator import generate  # noqa: E402
from retriever import retrieve  # noqa: E402

GROUND_TRUTH_PATH = Path(__file__).parent.parent / "eval" / "ground_truth.json"
RESULTS_PATH = Path(__file__).parent.parent / "eval" / "results.json"
STRATEGIES = ["sliding", "hierarchical", "sentence_window"]
TOP_N = 5
INTER_QUESTION_SLEEP = 1   # seconds between questions (OpenAI rate-limit headroom)
RETRIEVE_SLEEP = 7         # seconds between retrieve() calls (Cohere trial = 10 RPM)
RATE_LIMIT_BACKOFF = 65    # seconds to wait after a Cohere 429

client = OpenAI()


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------

def score_faithfulness(question: str, answer: str, contexts: list[str]) -> float:
    """Does the answer contain only claims supported by the contexts?"""
    context_block = "\n---\n".join(contexts[:3])
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[{
            "role": "user",
            "content": (
                "Score whether the answer is fully supported by the source contexts.\n"
                "Answer ONLY with a number between 0.0 and 1.0. "
                "1.0 = every claim in the answer is in the contexts. "
                "0.0 = answer contradicts or ignores the contexts.\n"
                f"Question: {question}\n"
                f"Answer: {answer}\n"
                f"Contexts: {context_block}\n"
                "Score:"
            ),
        }],
    )
    return float(resp.choices[0].message.content.strip())


def score_relevancy(question: str, answer: str) -> float:
    """Does the answer actually address the question?"""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[{
            "role": "user",
            "content": (
                "Score whether the answer directly addresses the question.\n"
                "Answer ONLY with a number between 0.0 and 1.0. "
                "1.0 = answer fully addresses the question. "
                "0.0 = answer is off-topic or refuses without reason.\n"
                f"Question: {question}\n"
                f"Answer: {answer}\n"
                "Score:"
            ),
        }],
    )
    return float(resp.choices[0].message.content.strip())


def score_recall(question: str, ground_truth: str, contexts: list[str]) -> float:
    """Is the ground truth answer findable in the retrieved contexts?"""
    context_block = "\n---\n".join(contexts[:3])
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[{
            "role": "user",
            "content": (
                "Score whether the correct answer to the question is present in the "
                "retrieved contexts.\n"
                "Answer ONLY with a number between 0.0 and 1.0. "
                "1.0 = the contexts contain the correct answer. "
                "0.0 = the contexts do not contain the information needed.\n"
                f"Question: {question}\n"
                f"Correct answer: {ground_truth}\n"
                f"Contexts: {context_block}\n"
                "Score:"
            ),
        }],
    )
    return float(resp.choices[0].message.content.strip())


# ---------------------------------------------------------------------------
# Pipeline helper
# ---------------------------------------------------------------------------

def _run_pipeline(question: str, strategy: str) -> dict[str, Any]:
    """Retrieve + generate for one question, with one Cohere-429 retry."""
    for attempt in range(2):
        try:
            chunks = retrieve(question, strategy, top_n=TOP_N)
            break
        except Exception as exc:
            if "429" in str(exc) or "TooManyRequests" in type(exc).__name__:
                if attempt == 0:
                    print(f"    ⚠ Cohere rate-limited — waiting {RATE_LIMIT_BACKOFF}s…")
                    time.sleep(RATE_LIMIT_BACKOFF)
                    continue
            raise
    result = generate(question, chunks)
    return {
        "question": question,
        "answer": result["answer"],
        "contexts": [c["context_text"] for c in chunks],
        "confidence": result["confidence"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ground_truth: list[dict[str, Any]] = json.loads(GROUND_TRUTH_PATH.read_text())
    n = len(ground_truth)
    print(f"Loaded {n} questions from {GROUND_TRUTH_PATH.name}\n")

    all_results: dict[str, Any] = {}
    summary: list[dict[str, Any]] = []

    for strategy in STRATEGIES:
        print(f"── {strategy} ──────────────────────────────────────────────")

        f_scores: list[float] = []
        r_scores: list[float] = []
        c_scores: list[float] = []
        rows: list[dict[str, Any]] = []

        for i, item in enumerate(ground_truth, 1):
            q = item["question"]
            gt = item["ground_truth_answer"]

            # retrieve + generate
            out = _run_pipeline(q, strategy)

            # score
            f = score_faithfulness(q, out["answer"], out["contexts"])
            r = score_relevancy(q, out["answer"])
            c = score_recall(q, gt, out["contexts"])

            f_scores.append(f)
            r_scores.append(r)
            c_scores.append(c)

            print(f"  [Q{i:02d}/{n}] F={f:.2f} R={r:.2f} C={c:.2f} — {q[:60]}")

            rows.append({
                "question": q,
                "answer": out["answer"],
                "ground_truth": gt,
                "confidence": out["confidence"],
                "scores": {"faithfulness": f, "answer_relevancy": r, "context_recall": c},
            })

            if i < n:
                time.sleep(RETRIEVE_SLEEP + INTER_QUESTION_SLEEP)

        # aggregate
        faith_mean = round(sum(f_scores) / n, 4)
        rel_mean   = round(sum(r_scores) / n, 4)
        rec_mean   = round(sum(c_scores) / n, 4)
        avg        = round((faith_mean + rel_mean + rec_mean) / 3, 4)

        scores = {
            "faithfulness":     faith_mean,
            "answer_relevancy": rel_mean,
            "context_recall":   rec_mean,
            "avg":              avg,
        }
        all_results[strategy] = {"scores": scores, "rows": rows}
        summary.append({"strategy": strategy, **scores})

        print(
            f"\n  ✓ {strategy}: faithfulness={faith_mean:.2f}  "
            f"answer_relevancy={rel_mean:.2f}  "
            f"context_recall={rec_mean:.2f}  "
            f"avg={avg:.2f}\n"
        )

    # save
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(all_results, indent=2, ensure_ascii=False))
    print(f"Detailed results saved to {RESULTS_PATH}\n")

    # markdown table
    print(
        "| Strategy        | Faithfulness | Answer Relevancy | Context Recall | Avg Score |\n"
        "|-----------------|--------------|------------------|----------------|-----------|"
    )
    for s in summary:
        print(
            f"| {s['strategy']:<15} "
            f"| {s['faithfulness']:.2f}         "
            f"| {s['answer_relevancy']:.2f}             "
            f"| {s['context_recall']:.2f}           "
            f"| {s['avg']:.2f}      |"
        )

    print()
    best = max(summary, key=lambda s: s["avg"])
    print(f"Best strategy by avg score: {best['strategy']} ({best['avg']:.2f})")


if __name__ == "__main__":
    main()
