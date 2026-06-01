"""
RAG Document Cleaner
====================
Cleans PDF and DOCX files and produces clean .txt output
ready for the next step: chunking with metadata.

Fixes in this version:
  - DOCX with spaces in filename: file is copied to a temp path before opening
  - Auto-discovery limited to .pdf and .docx only (excludes requirements.txt etc.)
  - All paths resolved to absolute before processing

What is removed:
  - Images        (never extracted)
  - Tables        (char-level bbox exclusion in PDF; doc.paragraphs skips DOCX tables)
  - Page numbers  (Page N / Page N of M)
  - URLs and email addresses
  - Special / noise characters
  - Repeated whitespace and blank lines

Supported formats : .pdf  .docx
Output            : storage/cleaned_output/<filename>_cleaned.txt

Usage:
    python cleaner.py                        # auto-discover in current folder
    python cleaner.py file1.pdf file2.docx   # explicit files

Requirements:
    pip install pdfplumber python-docx
"""

import re
import sys
import shutil
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pdfplumber
from docx import Document


# ─────────────────────────────────────────────────────────────────────────────
# Output directory
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR = Path("storage/cleaned_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Cleaning pipeline
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    1. Remove Page N / Page N of M
    2. Remove URLs
    3. Remove emails
    4. Remove noise characters
    5. Collapse spaces
    6. Collapse blank lines
    """
    text = re.sub(r'\bPage\s+\d+(\s+of\s+\d+)?\b', '', text, flags=re.IGNORECASE)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+\.\S+', '', text)
    text = re.sub(r"[^\w\s.,;:!?()\-'\"]", ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_pdf(file_path: Path) -> str:
    """
    Extract text from PDF using pdfplumber.
    - No tables   : extract_text() directly
    - Has tables  : char-level iteration, exclude chars inside table bboxes
    - Images      : never accessed
    """
    pages_text = []

    with pdfplumber.open(str(file_path)) as pdf:
        for page in pdf.pages:
            tables = page.find_tables()

            if not tables:
                text = page.extract_text() or ""
            else:
                table_bboxes = [t.bbox for t in tables]
                non_table_chars = []
                for ch in page.chars:
                    in_table = any(
                        ch['x0']     >= bbox[0] and
                        ch['x1']     <= bbox[2] and
                        ch['top']    >= bbox[1] and
                        ch['bottom'] <= bbox[3]
                        for bbox in table_bboxes
                    )
                    if not in_table:
                        non_table_chars.append(ch['text'])
                text = "".join(non_table_chars)

            pages_text.append(text)

    return "\n\n".join(pages_text)


def load_docx(file_path: Path) -> str:
    """
    Extract text from DOCX using python-docx.

    FIX: python-docx fails on Windows when the filename contains spaces.
    Solution: copy the file to a temp directory with a safe name,
    open from there, then delete the temp copy.

    - doc.paragraphs skips ALL table cells (by design in python-docx)
    - Images are never accessed
    - Empty paragraphs filtered out
    """
    # Copy to temp file with no spaces in the name
    with tempfile.TemporaryDirectory() as tmp_dir:
        safe_path = Path(tmp_dir) / "document.docx"
        shutil.copy2(str(file_path), str(safe_path))

        doc = Document(str(safe_path))
        paragraphs = [
            p.text.strip()
            for p in doc.paragraphs
            if p.text.strip()
        ]

    return "\n".join(paragraphs)


# ─────────────────────────────────────────────────────────────────────────────
# Loader registry
# ─────────────────────────────────────────────────────────────────────────────

LOADERS = {
    ".pdf":  load_pdf,
    ".docx": load_docx,
}


# ─────────────────────────────────────────────────────────────────────────────
# Single-file pipeline
# ─────────────────────────────────────────────────────────────────────────────

def process_file(file_path_str: str) -> dict:
    """load -> clean -> save to OUTPUT_DIR/<stem>_cleaned.txt"""

    path = Path(file_path_str).resolve()
    ext  = path.suffix.lower()

    if not path.exists():
        return {
            "file":   path.name,
            "status": "error",
            "error":  f"File not found: {path}",
        }

    if ext not in LOADERS:
        return {
            "file":   path.name,
            "status": "error",
            "error":  f"Unsupported type '{ext}'. Supported: .pdf  .docx",
        }

    try:
        raw_text = LOADERS[ext](path)

        if not raw_text.strip():
            return {
                "file":   path.name,
                "status": "error",
                "error":  "No text extracted — file may be image-only or empty.",
            }

        cleaned_text = clean_text(raw_text)

        out_path = OUTPUT_DIR / (path.stem + "_cleaned.txt")
        out_path.write_text(cleaned_text, encoding="utf-8")

        reduction = round((1 - len(cleaned_text) / max(len(raw_text), 1)) * 100, 1)

        return {
            "file":          path.name,
            "status":        "success",
            "output":        str(out_path),
            "raw_chars":     len(raw_text),
            "cleaned_chars": len(cleaned_text),
            "reduction_pct": reduction,
        }

    except Exception as exc:
        return {
            "file":   path.name,
            "status": "error",
            "error":  str(exc),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Parallel runner
# ─────────────────────────────────────────────────────────────────────────────

def process_files(file_paths: list) -> list:
    """Process 1 to N files in parallel. Results in input order."""
    results = [None] * len(file_paths)
    with ThreadPoolExecutor() as executor:
        future_to_index = {
            executor.submit(process_file, path): idx
            for idx, path in enumerate(file_paths)
        }
        for future in as_completed(future_to_index):
            idx          = future_to_index[future]
            results[idx] = future.result()
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():

    if len(sys.argv) > 1:
        file_paths = sys.argv[1:]
    else:
        cwd        = Path(".")
        file_paths = [
            str(p) for p in sorted(cwd.iterdir())
            if p.suffix.lower() in LOADERS
            and "_cleaned" not in p.stem
        ]
        if not file_paths:
            print("\nNo PDF or DOCX files found in current directory.")
            print("Place your files here or pass them explicitly:")
            print("  python cleaner.py file.pdf file.docx\n")
            return

    print(f"\nCleaning {len(file_paths)} file(s) ...")
    print(f"Output -> {OUTPUT_DIR.resolve()}\n")

    for fp in file_paths:
        p = Path(fp).resolve()
        flag = "found" if p.exists() else "NOT FOUND"
        print(f"  {p.name:<55} [{flag}]")
    print()

    results = process_files(file_paths)

    print("=" * 65)
    for r in results:
        if r["status"] == "success":
            print(f"  OK   {r['file']}")
            print(f"       Output    : {r['output']}")
            print(f"       Raw chars : {r['raw_chars']:>10,}")
            print(f"       Cleaned   : {r['cleaned_chars']:>10,}")
            print(f"       Reduction : {r['reduction_pct']} %")
        else:
            print(f"  ERR  {r['file']}")
            print(f"       {r['error']}")
        print()

    success = sum(1 for r in results if r["status"] == "success")
    print("=" * 65)
    print(f"Done. {success} / {len(results)} file(s) cleaned successfully.")
    print(f"Next step -> chunking on files in: {OUTPUT_DIR.resolve()}\n")


if __name__ == "__main__":
    main()