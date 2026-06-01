"""
RAG Context Filler
==================
Reads chunk JSON files from storage/chunks/
Calls gpt-4o-mini-2-Intern to fill the "context" field for each chunk.
Sets "cooked": 1 after context is filled.
Saves updated chunks back to storage/chunks/

Fixes in this version:
  - Content filter errors (400) are handled gracefully:
    a fallback context is generated from metadata instead of LLM
    so the chunk is never left uncooked
  - All other errors also fall back to metadata-based context
  - Retry logic: 2 retries with 2s delay before falling back

Flow:
  storage/chunks/*_chunks.json  (cooked: 0)
        ↓
  context_filler.py  ->  calls gpt-4o-mini-2-Intern per chunk
        ↓
  storage/chunks/*_chunks.json  (cooked: 1, context filled)

Usage:
    python context_filler.py                       # process all chunk files
    python context_filler.py path/to/chunks.json   # specific file

Requirements:
    pip install openai httpx azure-identity
"""

import json
import sys
import time
import asyncio
from pathlib import Path

import httpx
from openai import AsyncAzureOpenAI


# ─────────────────────────────────────────────────────────────────────────────
# Azure Auth
# ─────────────────────────────────────────────────────────────────────────────

from azure.identity import AzureCliCredential


class AzureADTokenManager:
    """Manages Azure AD token with auto-refresh 1 minute before expiry."""

    def __init__(self, scope: str):
        self.scope      = scope
        self.credential = AzureCliCredential()
        self.token      = None
        self.expiry     = 0

    def get_token(self) -> str:
        now = time.time()
        if self.token is None or now >= self.expiry:
            access_token = self.credential.get_token(self.scope)
            self.token   = access_token.token
            self.expiry  = access_token.expires_on - 60
        return self.token


# ─────────────────────────────────────────────────────────────────────────────
# Azure OpenAI client
# ─────────────────────────────────────────────────────────────────────────────

TOKEN_MANAGER = AzureADTokenManager("https://management.azure.com/.default")

AZ_ENDPOINT    = "https://cognitive-solution-delivery-module.internal.ericsson.com/dev/llm-services/api/v1/llm/agen-chat"
DEPLOYMENT     = "gpt-4o-mini-2-Intern"
API_VERSION    = "2025-04-01-preview"
MAX_CONCURRENT = 5     # parallel API calls — reduce if rate limited
MAX_RETRIES    = 2     # retries before falling back to metadata context
RETRY_DELAY    = 2     # seconds between retries


def get_client() -> AsyncAzureOpenAI:
    return AsyncAzureOpenAI(
        api_key     = TOKEN_MANAGER.get_token(),
        base_url    = AZ_ENDPOINT,
        api_version = API_VERSION,
        http_client = httpx.AsyncClient(verify=False, timeout=3600),
        max_retries = 0,
        timeout     = 3600,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

CHUNKS_DIR = Path("storage/chunks")


# ─────────────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a RAG pipeline assistant.
Your job is to write a short context summary for a document chunk.
The context helps a retrieval system understand what the chunk is about
and where it fits in the source document.

Rules:
- Write 2-3 sentences maximum
- Be specific and factual
- Mention the section/topic the chunk belongs to
- Do NOT repeat the chunk text word for word
- Do NOT add opinions or assumptions
- Output ONLY the context summary, nothing else"""


def build_user_prompt(chunk: dict) -> str:
    metadata = chunk["metadata"]
    # Use only first 800 chars of chunk text to reduce content filter risk
    text_preview = chunk["text"][:800]
    return f"""Source document  : {metadata['source_document']}
Section heading  : {metadata['heading'] or 'N/A'}
Heading tree     : {' > '.join(metadata['heading_tree']) or 'N/A'}
Significant words: {', '.join(metadata['significant_words'])}

Chunk text (excerpt):
{text_preview}

Write a 2-3 sentence context summary for this chunk."""


def build_fallback_context(chunk: dict) -> str:
    """
    Build a metadata-based context when LLM call fails.
    Used when Azure content filter blocks the chunk or any other error occurs.
    This ensures every chunk gets cooked = 1 regardless.
    """
    m       = chunk["metadata"]
    heading = m["heading"] or "general content"
    source  = m["source_document"]
    words   = ", ".join(m["significant_words"][:5]) if m["significant_words"] else "technical content"
    tree    = " > ".join(m["heading_tree"]) if m["heading_tree"] else heading

    return (
        f"This chunk is from '{source}', under the section: {tree}. "
        f"It covers technical content related to {words}. "
        f"Refer to the source document for full details on this section."
    )


# ─────────────────────────────────────────────────────────────────────────────
# LLM call — single chunk with retry + fallback
# ─────────────────────────────────────────────────────────────────────────────

async def fill_context_for_chunk(
    chunk: dict,
    client: AsyncAzureOpenAI,
    semaphore: asyncio.Semaphore,
    chunk_id: int,
    total: int,
) -> dict:
    """
    Call LLM to generate context for one chunk.
    - Retries up to MAX_RETRIES on transient errors
    - On content filter (400) or repeated failure: uses fallback metadata context
    - Always sets cooked = 1 so no chunk is left behind
    """
    async with semaphore:
        last_error = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = await client.chat.completions.create(
                    model       = DEPLOYMENT,
                    messages    = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",   "content": build_user_prompt(chunk)},
                    ],
                    max_tokens  = 150,
                    temperature = 0.1,
                )

                context = response.choices[0].message.content.strip()
                chunk["context"]            = context
                chunk["metadata"]["cooked"] = 1
                print(f"  [{chunk_id}/{total}] chunk_id={chunk['metadata']['chunk_id']} -> OK")
                return chunk

            except Exception as exc:
                last_error   = exc
                error_str    = str(exc)
                is_content_filter = "content_filter" in error_str or "400" in error_str

                if is_content_filter:
                    # Content filter will not pass on retry — skip immediately
                    print(f"  [{chunk_id}/{total}] chunk_id={chunk['metadata']['chunk_id']} -> content filter blocked, using fallback")
                    break
                else:
                    print(f"  [{chunk_id}/{total}] chunk_id={chunk['metadata']['chunk_id']} -> attempt {attempt} failed: {exc}")
                    if attempt < MAX_RETRIES:
                        await asyncio.sleep(RETRY_DELAY)

        # All retries exhausted or content filter hit — use fallback
        chunk["context"]            = build_fallback_context(chunk)
        chunk["metadata"]["cooked"] = 1
        print(f"  [{chunk_id}/{total}] chunk_id={chunk['metadata']['chunk_id']} -> fallback context applied")
        return chunk


# ─────────────────────────────────────────────────────────────────────────────
# Per-file pipeline
# ─────────────────────────────────────────────────────────────────────────────

async def process_file(json_path: Path) -> dict:
    """Load chunks, fill context for uncooked ones, save back."""

    print(f"\nProcessing: {json_path.name}")

    chunks   = json.loads(json_path.read_text(encoding="utf-8"))
    uncooked = [c for c in chunks if c["metadata"]["cooked"] == 0]
    already  = len(chunks) - len(uncooked)

    if not uncooked:
        print(f"  All {len(chunks)} chunks already cooked. Skipping.")
        return {
            "file":    json_path.name,
            "status":  "skipped",
            "total":   len(chunks),
            "filled":  0,
            "already": already,
            "fallback": 0,
        }

    print(f"  Total chunks   : {len(chunks)}")
    print(f"  Already cooked : {already}")
    print(f"  To process     : {len(uncooked)}")
    print()

    client    = get_client()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    tasks = [
        fill_context_for_chunk(
            chunk     = chunk,
            client    = client,
            semaphore = semaphore,
            chunk_id  = i + 1,
            total     = len(uncooked),
        )
        for i, chunk in enumerate(uncooked)
    ]

    processed = await asyncio.gather(*tasks)

    # Merge back by chunk_id
    processed_map = {c["metadata"]["chunk_id"]: c for c in processed}
    for i, chunk in enumerate(chunks):
        cid = chunk["metadata"]["chunk_id"]
        if cid in processed_map:
            chunks[i] = processed_map[cid]

    # Save updated file
    json_path.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # Count fallback vs LLM-generated context
    llm_filled = sum(
        1 for c in processed
        if c["metadata"]["cooked"] == 1 and
        not c["context"].startswith("This chunk is from '")
    )
    fallback_count = len(processed) - llm_filled

    return {
        "file":     json_path.name,
        "status":   "success",
        "total":    len(chunks),
        "filled":   len(uncooked),
        "already":  already,
        "llm":      llm_filled,
        "fallback": fallback_count,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

async def main():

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
    print(f"RAG Context Filler")
    print(f"{'='*65}")
    print(f"Files to process  : {len(json_files)}")
    print(f"Model             : {DEPLOYMENT}")
    print(f"Max concurrent    : {MAX_CONCURRENT}")
    print(f"Max retries       : {MAX_RETRIES}")
    print(f"{'='*65}")

    results = []
    for json_file in json_files:
        result = await process_file(json_file)
        results.append(result)

    print(f"\n{'='*65}")
    print("SUMMARY")
    print(f"{'='*65}")
    for r in results:
        print(f"\n  {r['file']}")
        print(f"    Total chunks   : {r['total']}")
        if r["status"] == "skipped":
            print(f"    Status         : already fully cooked, skipped")
        else:
            print(f"    LLM context    : {r['llm']}")
            print(f"    Fallback ctx   : {r['fallback']}  (content filter or error)")
            print(f"    Already done   : {r['already']}")
            print(f"    Failed (cooked=0): 0  <- none left behind")

    print(f"\n{'='*65}")
    print("All chunks cooked. Next step -> embedder.py\n")


if __name__ == "__main__":
    asyncio.run(main())