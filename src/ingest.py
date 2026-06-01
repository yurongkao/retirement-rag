"""PDF ingestion pipeline for retirement RAG.

Extracts text from PDFs in /data, detects headings, and writes three chunking
strategy outputs to /data/chunks/.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import nltk
import pdfplumber
import tiktoken

nltk.download("punkt_tab", quiet=True)

DATA_DIR = Path(__file__).parent.parent / "data"
CHUNKS_DIR = DATA_DIR / "chunks"

_ENCODER = tiktoken.get_encoding("cl100k_base")

SLIDING_WINDOW_TOKENS = 400
SLIDING_WINDOW_OVERLAP = 100
HIERARCHICAL_MAX_TOKENS = 600
SENTENCE_WINDOW_SIZE = 2  # sentences on each side of the anchor sentence
SENTENCE_MIN_TOKENS = 30  # fragments shorter than this are merged forward


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

def _encode(text: str) -> list[int]:
    return _ENCODER.encode(text)


def _decode(tokens: list[int]) -> str:
    return _ENCODER.decode(tokens)


def _token_count(text: str) -> int:
    return len(_encode(text))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _derive_doc_name(pdf_path: Path) -> str:
    """Derive a human-readable document name from a PDF filename.

    Args:
        pdf_path: Path to the PDF file.
    Returns:
        Human-readable name (e.g. 'IRS Publication 590-B').
    """
    stem = pdf_path.stem
    # IRS pub naming convention: p590b → IRS Publication 590-B
    m = re.match(r"^p(\d+)([a-z]?)$", stem, re.IGNORECASE)
    if m:
        num, suffix = m.groups()
        return f"IRS Publication {num}{'-' + suffix.upper() if suffix else ''}"
    return stem.replace("_", " ").replace("-", " ").title()


def _chunk_id(doc_stem: str, strategy: str, index: int) -> str:
    safe = re.sub(r"[^a-z0-9]", "", doc_stem.lower())
    return f"{safe}_{strategy}_{index:04d}"


# Matches a Roman-numeral-style prefix at the start of a heading
# (e.g. "Vi." after title-casing "VI.").  Only IVXLCDM characters, 1–6 long.
_ROMAN_PREFIX_RE = re.compile(r"^([IVXLCDMivxlcdm]{1,6})\.")

# Prefix patterns for letter-spaced headings: Roman numerals or single A-Z
_SECTION_PREFIX_RE = re.compile(r"^([IVXLCDMivxlcdm]{1,6}|[A-Z])\.$")

# Manually verified corrections for SPD letter-spaced section headings.
# Keys are the collapsed, uppercased body (no spaces, no prefix).
HEADING_CORRECTIONS: dict[str, str] = {
    "INSERVICEWITHDRAWALSANDLOANS": "In-Service Withdrawals and Loans",
    "BASICPLANINFORMATION": "Basic Plan Information",
    "DISTRIBUTIONOFBENEFITS": "Distribution of Benefits",
    "PARTICIPANTRIGHTS": "Participant Rights",
    "SERVICESANDFEES": "Services and Fees",
    "OANROCEDURESOR": "Loan Procedures for AHS Retirement Partnership 401(k) Plan",
    "CONTRIBUTIONS": "Contributions",
}

# Matches a token like "II.P" where a Roman numeral prefix has a letter attached
_ROMAN_LETTER_RE = re.compile(r"^([IVXLCDMivxlcdm]{1,6}\.)([A-Za-z].*)$")


def _try_reconstruct_split_heading(line1: str, line2: str) -> str | None:
    """Attempt to reconstruct a letter-spaced heading split across two pdfplumber y-lines.

    Some PDFs render large letter-spaced headings where each word's first
    character lands on one y-position (large font) and the remaining characters
    land 2px lower (smaller font).  This function detects that pattern and
    reassembles the original words.

    The pattern is recognised when every content token in line 1 (after
    stripping the Roman-numeral prefix) is a single character, and line 2
    has the same number of content tokens (the remaining characters).

    Args:
        line1: The upper of the two adjacent heading lines.
        line2: The lower of the two adjacent heading lines.
    Returns:
        Reconstructed heading string (all-caps, ready for _clean_heading),
        or None if the pattern is not matched.
    """
    words1 = line1.split()
    if not words1:
        return None

    # Extract prefix from line 1
    prefix = ""
    body1 = words1
    if _SECTION_PREFIX_RE.match(words1[0]):
        prefix = words1[0].upper()
        body1 = words1[1:]
    else:
        m = _ROMAN_LETTER_RE.match(words1[0])
        if m:
            prefix = m.group(1).upper()
            body1 = [m.group(2)] + words1[1:]

    if not body1:
        return None

    # All body tokens in line 1 must be single characters
    if not all(len(w) == 1 for w in body1):
        return None

    words2 = line2.split()
    if not words2 or len(body1) != len(words2):
        return None

    reconstructed = [a.upper() + b.upper() for a, b in zip(body1, words2)]
    body_str = " ".join(reconstructed)
    return f"{prefix} {body_str}".strip() if prefix else body_str


def _clean_heading(text: str) -> str:
    """Normalise a raw heading string extracted from PDF.

    Passes in order:

    1. Trailing page-number strip — remove one or more bare integers at the
       end (e.g. "…Plan 57388 3" → "…Plan").

    2. HEADING_CORRECTIONS lookup — extract an optional Roman-numeral or
       lettered section prefix (e.g. "VI.", "A."), collapse the body to an
       uppercase key, and check the lookup table.  This runs regardless of
       whether letter-spacing is detected, so it handles fully and partially
       letter-spaced headings ("OAN ROCEDURES OR", "III. C ONTRIBUTIONS") as
       well as headings reconstructed by _try_reconstruct_split_heading.

    3. Letter-spacing fallback — triggered when >40 % of tokens are single
       characters and the lookup above failed.  Title-cases the collapsed body
       and prepends the prefix.

    4. Normal path — for headings with no letter-spacing artifacts.  If fully
       uppercase, converts to title case and restores Roman-numeral prefix
       capitalisation.

    Args:
        text: Raw heading string from the PDF line.
    Returns:
        Cleaned heading string.
    """
    # Pass 1 — strip one or more trailing bare integers
    text = re.sub(r"(\s+\d+)+$", "", text).strip()

    words = text.split()
    if not words:
        return text

    # Extract optional section prefix (shared by all subsequent passes)
    prefix = ""
    body_words = words
    if _SECTION_PREFIX_RE.match(words[0]):
        prefix = words[0].upper()
        body_words = words[1:]

    # Pass 2 — HEADING_CORRECTIONS lookup on collapsed body
    collapsed_body = "".join(body_words).upper()
    if collapsed_body in HEADING_CORRECTIONS:
        correction = HEADING_CORRECTIONS[collapsed_body]
        return f"{prefix} {correction}".strip() if prefix else correction

    single_ratio = sum(1 for w in words if len(w) == 1) / len(words)

    if single_ratio > 0.4:
        # Pass 3 — letter-spacing fallback: title-case the body
        body_str = "".join(body_words)
        result = body_str.title()
        return f"{prefix} {result}".strip() if prefix else result

    # Pass 4 — normal path
    if text == text.upper() and any(c.isalpha() for c in text):
        text = text.title()
        text = _ROMAN_PREFIX_RE.sub(lambda m: m.group(0).upper(), text)
    return text


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def _is_heading(line_text: str, avg_size: float, followed_by_blank: bool) -> bool:
    """Return True if a PDF line should be treated as a section heading.

    Recognises five patterns:
    - Font size > 12 pt (applies to any document)
    - All-caps text > 3 chars (IRS-style headers)
    - Roman-numeral prefix: ^[IVX]+\\. [A-Z]  (SPD section headers)
    - Lettered prefix: ^[A-Z]\\. [A-Z]         (SPD subsection headers)
    - Short (<80 chars), no trailing period, followed by a blank line

    Args:
        line_text: Stripped text of the line.
        avg_size: Average font size of words on the line.
        followed_by_blank: True when the vertical gap to the next line
            exceeds roughly one blank line's worth of space.
    Returns:
        True if the line is a heading.
    """
    if avg_size > 12.0:
        return True
    if line_text.isupper() and len(line_text) > 3 and not re.fullmatch(r"[\d\W]+", line_text):
        return True
    if re.match(r"^[IVX]+\.\s+[A-Z]", line_text):
        return True
    if re.match(r"^[A-Z]\.\s+[A-Z]", line_text):
        return True
    if len(line_text) < 80 and not line_text.endswith(".") and followed_by_blank:
        return True
    return False


def extract_blocks(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract text blocks from a PDF, segmented by detected headings.

    Delegates heading classification to _is_heading().  Lines are collected
    into a per-page list before processing so that lookahead (blank-line gap
    detection) is possible.

    Args:
        pdf_path: Path to the PDF file.
    Returns:
        List of dicts with keys: text, section_title, document_name, page_number.
    """
    doc_name = _derive_doc_name(pdf_path)
    blocks: list[dict[str, Any]] = []
    current_section = "Introduction"
    pending: list[str] = []
    current_page = 1

    def _flush() -> None:
        nonlocal pending
        body = " ".join(pending).strip()
        if body:
            blocks.append(
                {
                    "text": body,
                    "section_title": current_section,
                    "document_name": doc_name,
                    "page_number": current_page,
                }
            )
        pending = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            current_page = page_num
            try:
                words = page.extract_words(extra_attrs=["size", "fontname"])
            except Exception:
                words = page.extract_words()

            if not words:
                continue

            # Group words into lines by rounding vertical position to nearest 2 pts
            line_map: dict[int, list[dict]] = {}
            for w in words:
                key = round(float(w.get("top", 0)) / 2) * 2
                line_map.setdefault(key, []).append(w)

            # Build an ordered list so we can look ahead for blank-line gaps
            page_lines: list[tuple[int, str, float]] = []
            for top_key in sorted(line_map):
                line_words = sorted(line_map[top_key], key=lambda w: w["x0"])
                line_text = " ".join(w["text"] for w in line_words).strip()
                if not line_text:
                    continue
                sizes = [float(w.get("size", 0) or 0) for w in line_words]
                avg_size = sum(sizes) / len(sizes) if sizes else 0.0
                page_lines.append((top_key, line_text, avg_size))

            # Merge letter-spaced heading fragments split across two y-positions.
            # Large-font headings sometimes render first-chars on one y-line and
            # remaining chars 2px lower; reconstruct them into a single line.
            merged_lines: list[tuple[int, str, float]] = []
            j = 0
            while j < len(page_lines):
                top_key, line_text, avg_size = page_lines[j]
                if j + 1 < len(page_lines):
                    nt, ntext, nsize = page_lines[j + 1]
                    if nt - top_key <= 4 and avg_size >= 12 and nsize >= 12:
                        reconstructed = _try_reconstruct_split_heading(line_text, ntext)
                        if reconstructed is not None:
                            merged_lines.append((top_key, reconstructed, avg_size))
                            j += 2
                            continue
                merged_lines.append((top_key, line_text, avg_size))
                j += 1
            page_lines = merged_lines

            for idx, (top_key, line_text, avg_size) in enumerate(page_lines):
                if idx + 1 < len(page_lines):
                    gap = page_lines[idx + 1][0] - top_key
                    # A blank line gap is roughly 1.8× the current font size (≥18 pt)
                    followed_by_blank = gap > max(avg_size * 1.8, 18)
                else:
                    followed_by_blank = True  # last line on page — treat as blank-followed

                if _is_heading(line_text, avg_size, followed_by_blank):
                    _flush()
                    current_section = _clean_heading(line_text)
                else:
                    pending.append(line_text)

        _flush()

    return blocks


# ---------------------------------------------------------------------------
# Strategy A: Fixed sliding window (400 tokens, 100-token overlap)
# ---------------------------------------------------------------------------

def chunk_sliding_window(
    blocks: list[dict[str, Any]],
    doc_stem: str,
    window: int = SLIDING_WINDOW_TOKENS,
    overlap: int = SLIDING_WINDOW_OVERLAP,
) -> list[dict[str, Any]]:
    """Chunk document text with a fixed sliding token window.

    Concatenates all blocks into a single token sequence, then emits windows
    of `window` tokens sliding by `window - overlap` tokens each step.

    Args:
        blocks: Output of extract_blocks.
        doc_stem: PDF filename stem used for chunk ID generation.
        window: Window size in tokens.
        overlap: Overlap between adjacent windows in tokens.
    Returns:
        List of chunk dicts.
    """
    if not blocks:
        return []

    doc_name = blocks[0]["document_name"]
    all_tokens: list[int] = []
    token_meta: list[tuple[str, int]] = []  # (section_title, page_number) per token

    for block in blocks:
        toks = _encode(block["text"])
        all_tokens.extend(toks)
        token_meta.extend([(block["section_title"], block["page_number"])] * len(toks))

    chunks: list[dict[str, Any]] = []
    stride = window - overlap
    pos = 0

    while pos < len(all_tokens):
        end = min(pos + window, len(all_tokens))
        chunk_toks = all_tokens[pos:end]
        text = _decode(chunk_toks)
        section_title, page_number = token_meta[pos]

        chunks.append(
            {
                "chunk_id": _chunk_id(doc_stem, "sliding", len(chunks)),
                "text": text,
                "context_text": text,
                "document_name": doc_name,
                "section_title": section_title,
                "page_number": page_number,
                "strategy": "sliding",
                "token_count": len(chunk_toks),
            }
        )
        if end == len(all_tokens):
            break
        pos += stride

    return chunks


# ---------------------------------------------------------------------------
# Strategy B: Hierarchical (section boundaries → sub-chunk if > 600 tokens)
# ---------------------------------------------------------------------------

def chunk_hierarchical(
    blocks: list[dict[str, Any]],
    doc_stem: str,
    max_tokens: int = HIERARCHICAL_MAX_TOKENS,
) -> list[dict[str, Any]]:
    """Chunk at section boundaries, sub-chunking sections that exceed max_tokens.

    Args:
        blocks: Output of extract_blocks.
        doc_stem: PDF filename stem used for chunk ID generation.
        max_tokens: Token threshold above which a section is further split.
    Returns:
        List of chunk dicts.
    """
    if not blocks:
        return []

    doc_name = blocks[0]["document_name"]

    # Aggregate blocks by section (preserving order)
    section_order: list[str] = []
    sections: dict[str, dict[str, Any]] = {}
    for block in blocks:
        title = block["section_title"]
        if title not in sections:
            section_order.append(title)
            sections[title] = {
                "section_title": title,
                "document_name": doc_name,
                "page_number": block["page_number"],
                "text": block["text"],
            }
        else:
            sections[title]["text"] += " " + block["text"]

    chunks: list[dict[str, Any]] = []
    sub_overlap = SLIDING_WINDOW_OVERLAP

    for title in section_order:
        sec = sections[title]
        toks = _encode(sec["text"])

        if len(toks) <= max_tokens:
            text = sec["text"]
            chunks.append(
                {
                    "chunk_id": _chunk_id(doc_stem, "hier", len(chunks)),
                    "text": text,
                    "context_text": text,
                    "document_name": doc_name,
                    "section_title": title,
                    "page_number": sec["page_number"],
                    "strategy": "hierarchical",
                    "token_count": len(toks),
                }
            )
        else:
            stride = max_tokens - sub_overlap
            pos = 0
            while pos < len(toks):
                end = min(pos + max_tokens, len(toks))
                sub_toks = toks[pos:end]
                text = _decode(sub_toks)
                chunks.append(
                    {
                        "chunk_id": _chunk_id(doc_stem, "hier", len(chunks)),
                        "text": text,
                        "context_text": text,
                        "document_name": doc_name,
                        "section_title": title,
                        "page_number": sec["page_number"],
                        "strategy": "hierarchical",
                        "token_count": len(sub_toks),
                    }
                )
                if end == len(toks):
                    break
                pos += stride

    # Fix 3: drop orphan-heading chunks (text == section_title) and stubs < 15 tokens
    chunks = [
        c for c in chunks
        if c["text"].strip() != c["section_title"].strip() and c["token_count"] >= 15
    ]
    return chunks


# ---------------------------------------------------------------------------
# Sentence merge helper
# ---------------------------------------------------------------------------

def _merge_short_sentences(
    sentences: list[dict[str, Any]],
    min_tokens: int = SENTENCE_MIN_TOKENS,
) -> list[dict[str, Any]]:
    """Merge sentence fragments shorter than min_tokens into the next sentence.

    Handles IRS-style over-splits caused by abbreviations ('Sec.', 'e.g.',
    'i.e.', 'vs.') and decimal numbers.  Metadata (section_title, page_number)
    is taken from the first sentence in each merged group.

    Args:
        sentences: Flat list of sentence dicts with keys text/section_title/page_number.
        min_tokens: Minimum token count; fragments below this are merged forward.
    Returns:
        New list with short fragments absorbed into their successors.
    """
    merged: list[dict[str, Any]] = []
    i = 0
    while i < len(sentences):
        current = dict(sentences[i])
        # Keep absorbing the next sentence while still under the threshold
        while _token_count(current["text"]) < min_tokens and i + 1 < len(sentences):
            i += 1
            current["text"] = current["text"] + " " + sentences[i]["text"]
        merged.append(current)
        i += 1
    return merged


# ---------------------------------------------------------------------------
# Strategy C: Sentence-window (embed per sentence, ±2-sentence context)
# ---------------------------------------------------------------------------

def chunk_sentence_window(
    blocks: list[dict[str, Any]],
    doc_stem: str,
    window_size: int = SENTENCE_WINDOW_SIZE,
) -> list[dict[str, Any]]:
    """Split into sentences; store each with a surrounding context window.

    The `text` field holds the single sentence (the embedding unit).
    The `context_text` field holds ±window_size sentences around it (used
    at generation time for richer grounding).

    Args:
        blocks: Output of extract_blocks.
        doc_stem: PDF filename stem used for chunk ID generation.
        window_size: Number of sentences on each side of the anchor sentence.
    Returns:
        List of chunk dicts.
    """
    if not blocks:
        return []

    doc_name = blocks[0]["document_name"]

    raw: list[dict[str, Any]] = []
    for block in blocks:
        for sent in nltk.sent_tokenize(block["text"]):
            sent = sent.strip()
            if sent:
                raw.append(
                    {
                        "text": sent,
                        "section_title": block["section_title"],
                        "page_number": block["page_number"],
                    }
                )

    flat = _merge_short_sentences(raw)

    chunks: list[dict[str, Any]] = []
    for i, item in enumerate(flat):
        lo = max(0, i - window_size)
        hi = min(len(flat), i + window_size + 1)
        context_text = " ".join(s["text"] for s in flat[lo:hi])
        text = item["text"]
        chunks.append(
            {
                "chunk_id": _chunk_id(doc_stem, "sw", len(chunks)),
                "text": text,
                "context_text": context_text,
                "document_name": doc_name,
                "section_title": item["section_title"],
                "page_number": item["page_number"],
                "strategy": "sentence_window",
                "token_count": _token_count(text),
            }
        )

    return chunks


# ---------------------------------------------------------------------------
# Back-matter filtering (Fix 2)
# ---------------------------------------------------------------------------

def _has_dense_page_numbers(text: str, window: int = 100, threshold: int = 5) -> bool:
    """Return True if any 100-char window contains ≥5 isolated page-number tokens.

    Used to detect index entries like '14, 22, 37' or table-of-contents lines.
    Digits that are part of comma-grouped numbers (e.g. '1,000' → '1' and '000')
    or immediately adjacent to another digit are excluded so that dollar amounts,
    percentages, and IRS publication numbers (e.g. '590' in 'IRS.gov/590-b') do
    not generate false positives.

    Args:
        text: Chunk text to inspect.
        window: Character window width.
        threshold: Minimum isolated page-number matches within the window.
    Returns:
        True if the text looks like an index or TOC entry.
    """
    positions: list[int] = []
    for m in re.finditer(r"\b\d{1,3}\b", text):
        start, end = m.start(), m.end()
        # Skip digits that are the tail of a comma-grouped number (e.g. ",000")
        if start > 0 and text[start - 1] == ",":
            continue
        # Skip digits whose immediate successor is a comma then a digit (e.g. "1,")
        if end < len(text) and text[end] == "," and end + 1 < len(text) and text[end + 1].isdigit():
            continue
        positions.append(start)
    for i in range(len(positions) - threshold + 1):
        if positions[i + threshold - 1] - positions[i] < window:
            return True
    return False


def _filter_backmatter(
    chunks: list[dict[str, Any]],
    doc_name: str,
    strategy: str,
) -> tuple[list[dict[str, Any]], int]:
    """Drop low-quality and back-matter chunks from a single document's output.

    Removes chunks that match any of:
    (a) token_count < 15 — too short to be useful
    (b) digit-to-word ratio > 0.35 — RMD tables, index page columns
    (c) 3+ page-number patterns within any 100-char window — index entries
    (d) section_title contains "Fileid:" — internal IRS XML metadata headers

    Args:
        chunks: All chunks for one document + strategy.
        doc_name: Used for the printed filter report.
        strategy: Used for the printed filter report.
    Returns:
        Tuple of (kept_chunks, n_dropped).
    """
    kept: list[dict[str, Any]] = []
    dropped = 0
    for chunk in chunks:
        text = chunk["text"]
        if chunk["token_count"] < 15:
            dropped += 1
            continue
        words = text.split()
        if words:
            digit_ratio = sum(1 for w in words if re.fullmatch(r"\d+", w)) / len(words)
            if digit_ratio > 0.35:
                dropped += 1
                continue
        if _has_dense_page_numbers(text):
            dropped += 1
            continue
        if "fileid:" in chunk["section_title"].lower():
            dropped += 1
            continue
        kept.append(chunk)
    if dropped:
        print(f"      [{strategy}] filtered {dropped} back-matter chunk(s) from {doc_name}")
    return kept, dropped


# ---------------------------------------------------------------------------
# Per-document ingestion
# ---------------------------------------------------------------------------

def ingest_pdf(pdf_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Run all three chunking strategies on a single PDF.

    Args:
        pdf_path: Path to the PDF file.
    Returns:
        Dict mapping strategy key → list of chunks.
    """
    t0 = time.time()
    blocks = extract_blocks(pdf_path)
    print(f"    {len(blocks)} blocks extracted in {time.time() - t0:.1f}s")

    doc_stem = pdf_path.stem
    doc_name = blocks[0]["document_name"] if blocks else pdf_path.stem

    results: dict[str, list[dict[str, Any]]] = {}
    for strategy, raw_chunks in [
        ("sliding", chunk_sliding_window(blocks, doc_stem)),
        ("hierarchical", chunk_hierarchical(blocks, doc_stem)),
        ("sentence_window", chunk_sentence_window(blocks, doc_stem)),
    ]:
        filtered, _ = _filter_backmatter(raw_chunks, doc_name, strategy)
        results[strategy] = filtered
    return results


# ---------------------------------------------------------------------------
# Summary + main
# ---------------------------------------------------------------------------

def _print_summary(strategy: str, chunks: list[dict[str, Any]]) -> None:
    if not chunks:
        print(f"  {strategy:<22} total=    0")
        return
    counts = [c["token_count"] for c in chunks]
    n = len(counts)
    avg = sum(counts) / n
    print(
        f"  {strategy:<22} total={n:>5}  avg={avg:>6.1f}"
        f"  min={min(counts):>4}  max={max(counts):>4}"
    )


def run_ingestion() -> None:
    """Ingest all PDFs in DATA_DIR and write chunk JSON files to CHUNKS_DIR."""
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {DATA_DIR}. Add PDFs and re-run.")
        return

    print(f"Found {len(pdf_files)} PDF(s): {[p.name for p in pdf_files]}\n")

    all_chunks: dict[str, list[dict[str, Any]]] = {
        "sliding": [],
        "hierarchical": [],
        "sentence_window": [],
    }

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")
        for strategy, chunks in ingest_pdf(pdf_path).items():
            all_chunks[strategy].extend(chunks)
            print(f"    [{strategy}] {len(chunks)} chunks")
        print()

    output_files = {
        "sliding": CHUNKS_DIR / "chunks_sliding.json",
        "hierarchical": CHUNKS_DIR / "chunks_hierarchical.json",
        "sentence_window": CHUNKS_DIR / "chunks_sentence_window.json",
    }

    for strategy, out_path in output_files.items():
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(all_chunks[strategy], fh, indent=2, ensure_ascii=False)
        print(f"Saved → {out_path.relative_to(DATA_DIR.parent)}")

    print("\n=== Summary ===")
    print(f"  {'strategy':<22} {'total':>7}  {'avg':>8}  {'min':>6}  {'max':>6}")
    print("  " + "-" * 55)
    for strategy in ["sliding", "hierarchical", "sentence_window"]:
        _print_summary(strategy, all_chunks[strategy])


if __name__ == "__main__":
    run_ingestion()
