"""
RAG Retriever
=============
Queries ChromaDB collections using semantic search.
Embeds the user query locally (same model as embedder.py)
and retrieves the top-K most relevant chunks.

Supports:
  - Single collection search
  - Multi-collection search (query across all documents at once)
  - Semantic search via bi-encoder (all-MiniLM-L6-v2)
  - Cross-encoder reranking (cross-encoder/ms-marco-MiniLM-L-6-v2)
  - Metadata filtering (by heading, source_document, etc.)

Pipeline:
  Query
    ↓
  Embed with all-MiniLM-L6-v2
    ↓
  ChromaDB ANN search → top_k × fetch_multiplier candidates  (fast, approximate)
    ↓
  CrossEncoder ms-marco-MiniLM-L-6-v2 → score all candidates (slow, precise)
    ↓
  Re-sort by cross-encoder score → return top_k

Usage:
    python retriever.py                          # interactive mode
    python retriever.py "your question here"     # single query mode

Requirements:
    pip install sentence-transformers chromadb
"""

import sys
import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer, CrossEncoder


# ─────────────────────────────────────────────────────────────────────────────
# Config  — must match embedder.py exactly
# ─────────────────────────────────────────────────────────────────────────────

CHROMA_DIR       = Path("storage/chromadb")
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"                       # bi-encoder for ANN search
RERANKER_MODEL   = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # cross-encoder for reranking
TOP_K            = 5                                          # final chunks returned
FETCH_MULTIPLIER = 3                                          # over-fetch factor for reranker


# ─────────────────────────────────────────────────────────────────────────────
# Load models
# ─────────────────────────────────────────────────────────────────────────────

print(f"\nLoading embedding model : {EMBEDDING_MODEL} ...", end=" ", flush=True)
model = SentenceTransformer(EMBEDDING_MODEL)
print("ready")

print(f"Loading reranker model  : {RERANKER_MODEL} ...", end=" ", flush=True)
reranker = CrossEncoder(RERANKER_MODEL)
print("ready\n")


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

def embed_query(query: str) -> list:
    """
    Embed the user query using the same local model as embedder.py.
    normalize_embeddings=True matches the indexing step for correct cosine distance.
    """
    return model.encode(
        query,
        normalize_embeddings=True,
    ).tolist()


def get_all_collections() -> list:
    """Return all ChromaDB collections (one per source document)."""
    return chroma_client.list_collections()


def format_result(rank: int, doc: str, metadata: dict, distance: float,
                  rerank_score: float = None) -> str:
    """Format a single retrieved chunk for display."""
    score        = round(1 - distance, 4)
    source       = metadata.get("source_document", "unknown")
    heading      = metadata.get("heading", "")
    heading_tree = metadata.get("heading_tree", "")
    context      = metadata.get("context", "")
    chunk_id     = metadata.get("chunk_id", "")

    rerank_line = (
        f"  Rerank score   : {rerank_score}  (cross-encoder logit)\n"
        if rerank_score is not None else ""
    )

    lines = [
        f"  {'─'*60}",
        f"  Rank           : #{rank}",
        f"  Embed score    : {score}  (1.0 = perfect match)",
        rerank_line.rstrip("\n"),
        f"  Chunk ID       : {chunk_id}",
        f"  Source         : {source}",
        f"  Heading        : {heading or 'N/A'}",
        f"  Heading tree   : {heading_tree or 'N/A'}",
        f"  Context        : {context[:150] + '...' if len(context) > 150 else context}",
        f"  {'─'*60}",
        f"  Text:",
        f"  {doc[:500] + '...' if len(doc) > 500 else doc}",
    ]
    return "\n".join(line for line in lines if line.strip() != "")


# ─────────────────────────────────────────────────────────────────────────────
# Core retrieval functions
# ─────────────────────────────────────────────────────────────────────────────

def search_single_collection(
    query: str,
    collection_name: str,
    top_k: int = TOP_K,
    where: dict = None,
) -> list:
    """
    Search a single ChromaDB collection (ANN only, no reranking).

    Args:
        query           : natural language question
        collection_name : ChromaDB collection name
        top_k           : number of results to return
        where           : optional metadata filter e.g. {"heading": "1.1 Overview"}

    Returns:
        list of result dicts with text, metadata, score, rerank_score=None
    """
    collection   = chroma_client.get_collection(collection_name)
    query_vector = embed_query(query)

    query_params = {
        "query_embeddings": [query_vector],
        "n_results":        top_k,
        "include":          ["documents", "metadatas", "distances"],
    }
    if where:
        query_params["where"] = where

    results = collection.query(**query_params)
    return _parse_results(results)


def search_all_collections(
    query: str,
    top_k: int = TOP_K,
    where: dict = None,
    fetch_multiplier: int = FETCH_MULTIPLIER,
) -> list:
    """
    ANN search across ALL collections simultaneously.
    Over-fetches by fetch_multiplier to give rerank_chunks() enough candidates.
    Does NOT rerank — call rerank_chunks() afterwards.

    Args:
        query            : natural language question
        top_k            : final number of chunks wanted (after reranking)
        where            : optional metadata filter
        fetch_multiplier : how many × top_k to fetch as reranker candidates

    Returns:
        list of up to top_k × fetch_multiplier chunks sorted by embedding score,
        each with rerank_score=None
    """
    collections  = get_all_collections()
    query_vector = embed_query(query)
    fetch_k      = top_k * fetch_multiplier

    all_results = []

    for col_info in collections:
        try:
            collection = chroma_client.get_collection(col_info.name)

            query_params = {
                "query_embeddings": [query_vector],
                "n_results":        min(fetch_k, collection.count()),
                "include":          ["documents", "metadatas", "distances"],
            }
            if where:
                query_params["where"] = where

            results = collection.query(**query_params)
            all_results.extend(_parse_results(results))

        except Exception as e:
            print(f"  Warning: could not query '{col_info.name}': {e}")

    # Initial sort by embedding score (lower distance = better)
    all_results.sort(key=lambda x: x["distance"])

    # Cap at fetch_k before handing to reranker
    return all_results[:fetch_k]


def rerank_chunks(query: str, chunks: list, top_k: int = TOP_K) -> list:
    """
    Rerank chunks using cross-encoder ms-marco-MiniLM-L-6-v2.

    Scores every (query, chunk_text) pair jointly — captures relevance signals
    that the bi-encoder misses. Adds 'rerank_score' to every chunk dict.

    Args:
        query  : original user question
        chunks : candidate chunks from search_all_collections()
        top_k  : how many top chunks to return after reranking

    Returns:
        top_k chunks sorted by rerank_score descending.
        Every chunk is guaranteed to have a 'rerank_score' float key.

    Note:
        rerank_score is a raw cross-encoder logit (can be negative or > 10).
        It is used for ranking only — not normalised.
        For a 0-1 display value: 1 / (1 + exp(-rerank_score)).
    """
    if not chunks:
        return chunks

    pairs     = [(query, c["text"]) for c in chunks]
    ce_scores = reranker.predict(pairs).tolist()

    for chunk, score in zip(chunks, ce_scores):
        chunk["rerank_score"] = round(float(score), 4)

    chunks_sorted = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    return chunks_sorted[:top_k]


def _parse_results(results: dict) -> list:
    """Parse raw ChromaDB query results into clean list of dicts."""
    parsed = []
    if not results["documents"] or not results["documents"][0]:
        return parsed

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        parsed.append({
            "text":         doc,
            "metadata":     meta,
            "distance":     dist,
            "score":        round(1 - dist, 4),
            "rerank_score": None,   # populated by rerank_chunks()
        })

    return parsed


# ─────────────────────────────────────────────────────────────────────────────
# Result formatting for downstream use (agent / LLM)
# ─────────────────────────────────────────────────────────────────────────────

def results_to_context(results: list) -> str:
    """
    Format retrieved chunks into a single context string
    ready to be passed to the LLM.

    Format:
        [1] Source: ... | Heading: ...
            Rerank score: ...
            <chunk text>

        [2] ...
    """
    lines = []
    for i, r in enumerate(results, 1):
        meta    = r["metadata"]
        source  = meta.get("source_document", "")
        heading = meta.get("heading", "")
        context = meta.get("context", "")
        lines.append(f"[{i}] Source: {source} | Heading: {heading}")
        if context:
            lines.append(f"     Context: {context}")
        if r.get("rerank_score") is not None:
            lines.append(f"     Rerank score: {r['rerank_score']}")
        lines.append(f"     {r['text']}")
        lines.append("")
    return "\n".join(lines)


def results_to_json(results: list) -> str:
    """Serialize results to JSON — useful for agent pipeline integration."""
    return json.dumps(results, indent=2, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# CLI — interactive + single query mode
# ─────────────────────────────────────────────────────────────────────────────

def run_query(query: str):
    """Run a full retrieval + reranking query and print formatted results."""

    collections = get_all_collections()
    if not collections:
        print("\nNo collections found in ChromaDB.")
        print("Run embedder.py first.\n")
        return

    print(f"\nQuery          : {query}")
    print(f"Collections    : {[c.name for c in collections]}")
    print(f"Top-K          : {TOP_K}  (fetch {TOP_K * FETCH_MULTIPLIER} → rerank → {TOP_K})")
    print(f"{'='*65}\n")

    # Step 1: ANN search
    print("Step 1: ANN search (ChromaDB)...")
    candidates = search_all_collections(query, top_k=TOP_K, fetch_multiplier=FETCH_MULTIPLIER)
    print(f"  → {len(candidates)} candidates retrieved\n")

    # Step 2: Cross-encoder reranking
    print("Step 2: Cross-encoder reranking...")
    results = rerank_chunks(query, candidates, top_k=TOP_K)
    print(f"  → {len(results)} chunks after reranking\n")

    if not results:
        print("No results found.")
        return

    print(f"Top {len(results)} reranked chunk(s):\n")
    for i, r in enumerate(results, 1):
        print(format_result(
            i, r["text"], r["metadata"], r["distance"],
            rerank_score=r.get("rerank_score"),
        ))
        print()

    # Context string sent to LLM
    print(f"\n{'='*65}")
    print("Context for LLM (passed to agent):")
    print(f"{'='*65}\n")
    print(results_to_context(results))


def main():

    if not CHROMA_DIR.exists():
        print(f"\nChromaDB not found at: {CHROMA_DIR.resolve()}")
        print("Run embedder.py first.\n")
        return

    collections = get_all_collections()
    if not collections:
        print("\nNo collections in ChromaDB. Run embedder.py first.\n")
        return

    print(f"{'='*65}")
    print(f"RAG Retriever  (bi-encoder + cross-encoder reranking)")
    print(f"{'='*65}")
    print(f"Embedding model  : {EMBEDDING_MODEL}  (local)")
    print(f"Reranker model   : {RERANKER_MODEL}  (local)")
    print(f"Top-K            : {TOP_K}")
    print(f"Fetch multiplier : {FETCH_MULTIPLIER}  (fetches {TOP_K * FETCH_MULTIPLIER} candidates)")
    print(f"Collections      : {len(collections)}")
    for col in collections:
        print(f"  {col.name:<50} {col.count():>5} vectors")
    print(f"{'='*65}")

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        run_query(query)

    else:
        print("\nInteractive mode. Type your question or 'exit' to quit.\n")

        while True:
            try:
                query = input("Query: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break

            if not query:
                continue
            if query.lower() in ("exit", "quit", "q"):
                print("Exiting.")
                break

            run_query(query)
            print()


if __name__ == "__main__":
    main()