"""Streamlit front-end for the retirement document Q&A system."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Make src/ importable when running from the project root
sys.path.insert(0, str(Path(__file__).parent / "src"))

from retriever import retrieve, build_index  # noqa: E402
from generator import generate              # noqa: E402

STRATEGIES = ["hierarchical", "sliding", "sentence_window"]
LOW_CONF_THRESHOLD = 0.45

st.set_page_config(
    page_title="Retirement Plan Q&A",
    page_icon="📄",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("Settings")

    strategy = st.selectbox(
        "Chunking strategy",
        STRATEGIES,
        help=(
            "sentence_window — best for precise citations; "
            "sliding — balanced; "
            "hierarchical — section-aware"
        ),
    )

    st.divider()

    st.subheader("Index management")

    if st.button("Re-index documents", use_container_width=True):
        progress = st.progress(0, text="Running ingest.py…")
        with st.spinner("Ingesting PDFs…"):
            result = subprocess.run(
                [sys.executable, "src/ingest.py"],
                capture_output=True,
                text=True,
            )
        if result.returncode != 0:
            st.error(f"Ingest failed:\n{result.stderr[-800:]}")
            st.stop()

        progress.progress(40, text=f"Building {strategy} index…")
        with st.spinner(f"Embedding chunks for '{strategy}'…"):
            build_index(strategy, force=True)

        progress.progress(100, text="Done.")
        time.sleep(0.6)
        progress.empty()
        st.success(f"'{strategy}' index rebuilt.")

    st.divider()
    st.caption(
        "Source documents: IRS Pub 575, IRS Pub 590-B, AHS 401(k) SPD. "
        "This tool is for informational purposes only and is not financial advice."
    )


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("Retirement Plan Document Q&A")
st.caption("Ask questions about your plan documents. Answers are grounded in the source text.")

question = st.text_input(
    "Your question",
    placeholder="e.g. What is the penalty for early 401k withdrawal?",
    label_visibility="collapsed",
)

search_clicked = st.button("Search", type="primary", use_container_width=False)

if search_clicked and question.strip():
    with st.spinner("Retrieving relevant passages…"):
        chunks = retrieve(question.strip(), strategy, top_n=5)

    with st.spinner("Generating answer…"):
        result = generate(question.strip(), chunks)

    answer = result["answer"]
    confidence = result["confidence"]
    sources = result["sources"]

    # --- Answer box ---------------------------------------------------------
    st.markdown("### Answer")
    st.markdown(
        f"""
        <div style="
            background:#f0f4ff;
            border-left:4px solid #4a6cf7;
            border-radius:6px;
            padding:1rem 1.2rem;
            font-size:1rem;
            line-height:1.6;
        ">{answer}</div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # --- Confidence meter ---------------------------------------------------
    pct = int(round(confidence * 100))
    st.markdown(f"**Source confidence** — {pct}%")
    st.progress(confidence)

    if confidence < LOW_CONF_THRESHOLD:
        st.warning(
            "This answer is based on limited source matches. "
            "Please consult a plan administrator or licensed advisor."
        )

    st.write("")

    # --- Sources used -------------------------------------------------------
    with st.expander("Sources used", expanded=True):
        if sources:
            for s in sources:
                st.markdown(
                    f"- **{s['document_name']}** — {s['section_title']}, p. {s['page_number']}"
                )
        else:
            st.write("No sources returned.")

    # --- Raw chunks (transparency) -----------------------------------------
    with st.expander("Retrieved chunks (top 3)", expanded=False):
        for i, chunk in enumerate(chunks[:3], 1):
            score = chunk.get("relevance_score", 0.0)
            st.markdown(
                f"**[{i}]** `{chunk['document_name']}` · "
                f"{chunk['section_title']} · p. {chunk['page_number']} · "
                f"score: `{score:.4f}`"
            )
            st.text(chunk["text"][:500])
            if i < 3:
                st.divider()

elif search_clicked and not question.strip():
    st.warning("Please enter a question before searching.")
