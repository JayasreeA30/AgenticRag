"""
RAG Embedder
============
Reads cooked chunk JSON files from storage/chunks/
Embeds text + context using a FREE LOCAL model (no API key needed).
Stores embeddings into ChromaDB (local vector database).

Local model: all-MiniLM-L6-v2
  - Downloads once (~90MB), cached forever after
  - 384 dimensions, fast, good quality for RAG
  - No API key, no internet needed after first download
  - No rate limits, no cost

Each document gets its own ChromaDB collection.

Usage:
    python embedder.py                        # embed all chunk files
    python embedder.py path/to/chunks.json    # specific file

Requirements:
    pip install sentence-transformers chromadb
"""

import json
import sys
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

CHUNKS_DIR      = Path("storage/chunks")
CHROMA_DIR      = Path("storage/chromadb")
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # free, local, ~90MB one-time download
BATCH_SIZE      = 64                    # larger = faster (no API rate limits)


# ─────────────────────────────────────────────────────────────────────────────
# Load local model  (downloaded once, cached at ~/.cache/huggingface/)
# ─────────────────────────────────────────────────────────────────────────────

print(f"\nLoading local embedding model: {EMBEDDING_MODEL}")
print("First run downloads ~90MB. After that it loads from cache instantly.\n")
model = SentenceTransformer(EMBEDDING_MODEL)
DIMENSIONS = model.get_sentence_embedding_dimension()
print(f"Model ready. Dimensions: {DIMENSIONS}\n")


# ─────────────────────────────────────────────────────────────────────────────
# ChromaDB client
# ─────────────────────────────────────────────────────────────────────────────

chroma_client = chromadb.PersistentClient(
    path     = str(CHROMA_DIR),
    settings = Settings(anonymized_telemetry=False),
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def sanitize_collection_name(name: str) -> str:
    """ChromaDB collection names: 3-63 chars, alphanumeric + underscore only."""
    name = re.sub(r'[^a-zA-Z0-9_]', '_', name)
    name = re.sub(r'_+', '_', name)
    name = name.strip('_')[:63]
    return (name + "_col")[:63] if len(name) < 3 else name.lower()


def build_embed_input(chunk: dict) -> str:
    """Combine context + text for richer semantic embedding."""
    context = chunk.get("context", "").strip()
    text    = chunk.get("text", "").strip()
    if context:
        return f"[context] {context}\n[content] {text}"
    return f"[content] {text}"


def embed_batch(texts: list) -> list:
    """Embed texts locally — fast, no API call needed."""
    embeddings = model.encode(
        texts,
        batch_size           = BATCH_SIZE,
        show_progress_bar    = False,
        normalize_embeddings = True,    # normalize for cosine similarity
    )
    return embeddings.tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Per-file pipeline
# ─────────────────────────────────────────────────────────────────────────────

def process_file(json_path: Path) -> dict:
    """Load chunks -> embed locally -> upsert into ChromaDB collection."""

    print(f"\nProcessing: {json_path.name}")

    chunks = json.loads(json_path.read_text(encoding="utf-8"))

    if not chunks:
        return {"file": json_path.name, "status": "error", "error": "No chunks found."}

    # One ChromaDB collection per source document
    source_doc      = chunks[0]["metadata"]["source_document"]
    collection_name = sanitize_collection_name(source_doc)

    collection = chroma_client.get_or_create_collection(
        name     = collection_name,
        metadata = {
            "source_document": source_doc,
            "embedding_model": EMBEDDING_MODEL,
            "hnsw:space":      "cosine",
        },
    )

    print(f"  Collection      : {collection_name}")
    print(f"  Source document : {source_doc}")
    print(f"  Total chunks    : {len(chunks)}")

    # Skip already embedded chunks — safe to re-run
    existing_ids = set(collection.get()["ids"])
    new_chunks   = [c for c in chunks if str(c["metadata"]["chunk_id"]) not in existing_ids]

    if not new_chunks:
        print(f"  All {len(chunks)} chunks already embedded. Skipping.")
        return {
            "file": json_path.name, "status": "skipped",
            "collection": collection_name, "total": len(chunks),
            "embedded": 0, "already": len(chunks),
        }

    print(f"  Already embedded: {len(existing_ids)}")
    print(f"  To embed        : {len(new_chunks)}")
    print()

    total_embedded = 0

    for batch_start in range(0, len(new_chunks), BATCH_SIZE):
        batch = new_chunks[batch_start : batch_start + BATCH_SIZE]
        end   = min(batch_start + BATCH_SIZE, len(new_chunks))

        print(f"  Embedding chunks {batch_start + 1}-{end} / {len(new_chunks)} ...", end=" ", flush=True)

        embed_inputs = [build_embed_input(c) for c in batch]
        embeddings   = embed_batch(embed_inputs)

        ids       = [str(c["metadata"]["chunk_id"]) for c in batch]
        documents = [c["text"] for c in batch]
        metadatas = [
            {
                "chunk_id":          c["metadata"]["chunk_id"],
                "chunk_length":      c["metadata"]["chunk_length"],
                "source_document":   c["metadata"]["source_document"],
                "chunk_features":    c["metadata"]["chunk_features"],
                "significant_words": ", ".join(c["metadata"]["significant_words"]),
                "heading":           c["metadata"]["heading"],
                "heading_tree":      " > ".join(c["metadata"]["heading_tree"]),
                "cooked":            c["metadata"]["cooked"],
                "context":           c.get("context", ""),
            }
            for c in batch
        ]

        collection.upsert(
            ids        = ids,
            embeddings = embeddings,
            documents  = documents,
            metadatas  = metadatas,
        )

        total_embedded += len(batch)
        print("done")

    print(f"\n  Total embedded  : {total_embedded}")

    return {
        "file": json_path.name, "status": "success",
        "collection": collection_name, "total": len(chunks),
        "embedded": total_embedded, "already": len(existing_ids),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():

    if len(sys.argv) > 1:
        json_files = [Path(p) for p in sys.argv[1:]]
    else:
        if not CHUNKS_DIR.exists():
            print(f"\nChunks folder not found: {CHUNKS_DIR.resolve()}")
            print("Run chunker.py first.\n")
            return

        json_files = sorted(CHUNKS_DIR.glob("*_chunks.json"))

        if not json_files:
            print(f"\nNo *_chunks.json files in {CHUNKS_DIR.resolve()}")
            print("Run chunker.py first.\n")
            return

    print(f"\n{'='*65}")
    print(f"RAG Embedder  (local model — no API key needed)")
    print(f"{'='*65}")
    print(f"Files to process  : {len(json_files)}")
    print(f"Embedding model   : {EMBEDDING_MODEL}  (local)")
    print(f"Dimensions        : {DIMENSIONS}")
    print(f"Batch size        : {BATCH_SIZE}")
    print(f"Vector DB         : ChromaDB (local)")
    print(f"DB path           : {CHROMA_DIR.resolve()}")
    print(f"Embed input       : text + context combined")
    print(f"{'='*65}")

    results = []
    for json_file in json_files:
        results.append(process_file(json_file))

    print(f"\n{'='*65}")
    print("SUMMARY")
    print(f"{'='*65}")
    for r in results:
        print(f"\n  {r['file']}")
        print(f"    Collection : {r.get('collection', 'N/A')}")
        print(f"    Total      : {r['total']} chunks")
        if r["status"] == "skipped":
            print(f"    Status     : already fully embedded, skipped")
        elif r["status"] == "success":
            print(f"    Embedded   : {r['embedded']} new chunks")
            print(f"    Already    : {r['already']} existing")
        else:
            print(f"    ERROR      : {r.get('error')}")

    print(f"\n{'='*65}")
    collections = chroma_client.list_collections()
    print(f"ChromaDB Collections ({len(collections)} total):")
    for col in collections:
        print(f"  {col.name:<50} {col.count():>5} vectors")

    print(f"\nAll done! Next step -> retriever.py\n")


if __name__ == "__main__":
    main()