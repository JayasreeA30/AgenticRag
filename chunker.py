"""
RAG Chunker
===========
Reads cleaned .txt files from storage/cleaned_output/
Produces chunks in the exact format from the instructions.

Chunking strategy:
  - Paragraph-based splitting (preserves semantic boundaries)
  - Token-aware sizing (max 300 tokens per chunk)
  - Word overlap between chunks (30 words) for context continuity
  - Heading detection to populate heading / heading_tree metadata

Output per file : storage/chunks/<filename>_chunks.json

Each chunk matches the required structure:
{
  "text": "...",
  "metadata": {
    "chunk_id": 1,
    "chunk_length": 120,
    "source_document": "filename.docx",
    "chunk_features": "semantic",
    "significant_words": ["VoLTE", "QCI", ...],
    "heading": "1.1 Overview",
    "heading_tree": ["1 Introduction", "1.1 Overview"],
    "cooked": 0
  },
  "context": ""
}

Usage:
    python chunker.py                              # all files in storage/cleaned_output/
    python chunker.py path/to/file_cleaned.txt     # specific file

Requirements:
    pip install tiktoken   (optional — falls back to word-based estimation)
"""

import re
import json
import sys
from pathlib import Path
from collections import Counter


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

INPUT_DIR  = Path("storage/cleaned_output")
OUTPUT_DIR = Path("storage/chunks")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_TOKENS    = 300   # max tokens per chunk
OVERLAP_WORDS = 30    # word overlap between chunks


# ─────────────────────────────────────────────────────────────────────────────
# Token counter  (tiktoken if available, else word-based estimate)
# ─────────────────────────────────────────────────────────────────────────────

try:
    import tiktoken
    _TOKENIZER = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_TOKENIZER.encode(text))

    print("[INFO] Using tiktoken (cl100k_base) for token counting.")

except ImportError:
    def count_tokens(text: str) -> int:
        # ~0.75 words per token approximation for English technical text
        return int(len(text.split()) * 0.75)

    print("[INFO] tiktoken not found. Using word-based token estimation.")
    print("       Install with: pip install tiktoken  (recommended)")


# ─────────────────────────────────────────────────────────────────────────────
# Stop words  (excluded from significant_words)
# ─────────────────────────────────────────────────────────────────────────────

STOP_WORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "is","are","was","were","be","been","being","have","has","had","do",
    "does","did","will","would","could","should","may","might","shall",
    "this","that","these","those","it","its","as","by","from","not","no",
    "if","so","than","then","when","where","which","who","what","how",
    "all","each","any","both","more","also","into","about","after","before",
    "can","per","their","they","them","there","such","other","one","two",
    "between","within","through","during","over","under","above","used",
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def extract_significant_words(text: str, top_n: int = 10) -> list:
    """Return top N most frequent meaningful words in the chunk."""
    words    = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    filtered = [w for w in words if w not in STOP_WORDS]
    return [w for w, _ in Counter(filtered).most_common(top_n)]


def detect_heading(line: str) -> bool:
    """
    Return True if line looks like a section heading.
    Rules: numbered (1. / 1.1 / 3.2.4), short (<100 chars), no trailing period.
    """
    line = line.strip()
    if not line:
        return False
    numbered   = bool(re.match(r'^\d+(\.\d+)*[\s\.]', line))
    short      = len(line) < 100
    no_dot_end = not line.endswith('.')
    return numbered and short and no_dot_end


# ─────────────────────────────────────────────────────────────────────────────
# Core chunking logic
# ─────────────────────────────────────────────────────────────────────────────

def chunk_text(text: str, source_document: str) -> list:
    """
    Split cleaned text into token-aware chunks with metadata.

    Steps:
      1. Walk lines one by one
      2. Detect headings — update heading_tree, do NOT add to chunk text
      3. Blank line = paragraph boundary = flush current chunk
      4. If adding a line would exceed MAX_TOKENS, flush first then carry
         OVERLAP_WORDS from the previous chunk into the new one
      5. Package each flushed chunk with full metadata
    """
    chunks         = []
    chunk_id       = 1
    current_lines  = []
    current_tokens = 0
    heading_stack  = []       # hierarchy e.g. ["1 Intro", "1.1 Overview"]
    current_heading = ""      # most recent heading line

    def flush(lines: list) -> None:
        nonlocal chunk_id
        joined = " ".join(" ".join(lines).split())   # normalize whitespace
        if not joined.strip():
            return

        chunks.append({
            "text": joined,
            "metadata": {
                "chunk_id":          chunk_id,
                "chunk_length":      len(joined.split()),
                "source_document":   source_document,
                "chunk_features":    "semantic",
                "significant_words": extract_significant_words(joined),
                "heading":           current_heading,
                "heading_tree":      list(heading_stack),
                "cooked":            0,
            },
            "context": ""
        })
        chunk_id += 1

    for line in text.splitlines():
        stripped = line.strip()

        # ── Heading ───────────────────────────────────────────────────────────
        if detect_heading(stripped):
            if current_lines:
                flush(current_lines)
                current_lines  = []
                current_tokens = 0

            current_heading = stripped
            m = re.match(r'^(\d+(\.\d+)*)', stripped)
            if m:
                depth          = m.group(1).count('.') + 1
                heading_stack  = heading_stack[:depth - 1]
                heading_stack.append(stripped)
            else:
                heading_stack  = [stripped]
            continue

        # ── Blank line = paragraph boundary ──────────────────────────────────
        if not stripped:
            if current_lines:
                flush(current_lines)
                current_lines  = []
                current_tokens = 0
            continue

        # ── Normal line: check token budget ──────────────────────────────────
        line_tokens = count_tokens(stripped)

        if current_tokens + line_tokens > MAX_TOKENS and current_lines:
            flush(current_lines)
            # Carry last OVERLAP_WORDS into next chunk for context continuity
            all_words     = " ".join(current_lines).split()
            overlap       = all_words[-OVERLAP_WORDS:] if len(all_words) > OVERLAP_WORDS else all_words
            current_lines  = [" ".join(overlap)] if overlap else []
            current_tokens = count_tokens(" ".join(current_lines))

        current_lines.append(stripped)
        current_tokens += line_tokens

    # Flush remaining lines
    if current_lines:
        flush(current_lines)

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Per-file pipeline
# ─────────────────────────────────────────────────────────────────────────────

def process_file(txt_path: Path) -> dict:
    """Read cleaned .txt → chunk → save .json"""
    try:
        text = txt_path.read_text(encoding="utf-8")

        if not text.strip():
            return {"file": txt_path.name, "status": "error", "error": "File is empty."}

        # Strip _cleaned suffix to recover original document name
        source_doc = re.sub(r'_cleaned$', '', txt_path.stem)

        chunks   = chunk_text(text, source_document=source_doc)

        out_path = OUTPUT_DIR / (txt_path.stem + "_chunks.json")
        out_path.write_text(
            json.dumps(chunks, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        avg_tokens = round(
            sum(count_tokens(c["text"]) for c in chunks) / max(len(chunks), 1)
        )

        return {
            "file":         txt_path.name,
            "status":       "success",
            "output":       str(out_path),
            "total_chunks": len(chunks),
            "avg_tokens":   avg_tokens,
        }

    except Exception as exc:
        return {"file": txt_path.name, "status": "error", "error": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():

    if len(sys.argv) > 1:
        txt_files = [Path(p) for p in sys.argv[1:]]
    else:
        if not INPUT_DIR.exists():
            print(f"\nInput folder not found: {INPUT_DIR.resolve()}")
            print("Run cleaner.py first.\n")
            return

        txt_files = sorted(INPUT_DIR.glob("*_cleaned.txt"))

        if not txt_files:
            print(f"\nNo *_cleaned.txt files in {INPUT_DIR.resolve()}")
            print("Run cleaner.py first.\n")
            return

    print(f"\nChunking {len(txt_files)} file(s) ...")
    print(f"Max tokens per chunk : {MAX_TOKENS}")
    print(f"Overlap words        : {OVERLAP_WORDS}")
    print(f"Output -> {OUTPUT_DIR.resolve()}\n")

    results = [process_file(f) for f in txt_files]

    print("=" * 65)
    for r in results:
        if r["status"] == "success":
            print(f"  OK   {r['file']}")
            print(f"       Output       : {r['output']}")
            print(f"       Total chunks : {r['total_chunks']}")
            print(f"       Avg tokens   : {r['avg_tokens']}")
        else:
            print(f"  ERR  {r['file']}")
            print(f"       {r['error']}")
        print()

    success = sum(1 for r in results if r["status"] == "success")
    print("=" * 65)
    print(f"Done. {success} / {len(results)} file(s) chunked.")
    print(f"JSON chunks saved in : {OUTPUT_DIR.resolve()}\n")


if __name__ == "__main__":
    main()