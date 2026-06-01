import sys, time, asyncio
import httpx
from openai import AsyncAzureOpenAI
from azure.identity import AzureCliCredential
from retriever import search_all_collections, results_to_context, get_all_collections

class AzureADTokenManager:
    def __init__(self, scope):
        self.scope = scope
        self.credential = AzureCliCredential()
        self.token = None
        self.expiry = 0
    def get_token(self):
        now = time.time()
        if self.token is None or now >= self.expiry:
            t = self.credential.get_token(self.scope)
            self.token = t.token
            self.expiry = t.expires_on - 60
        return self.token

TOKEN_MANAGER = AzureADTokenManager("https://management.azure.com/.default")
AZ_ENDPOINT   = "https://cognitive-solution-delivery-module.internal.ericsson.com/dev/llm-services/api/v1/llm/agen-chat"
DEPLOYMENT    = "gpt-4o-mini-2-Intern"
API_VERSION   = "2025-04-01-preview"
TOP_K         = 5

# ── Required headers for large prompts on Ericsson gateway ──
HEADERS = {
    "project-id":          "test",
    "app-name":            "test",
    "network-entity-id":   "test",
    "network-entity-name": "test",
    "env":                 "dev",
}

SYSTEM_PROMPT = "You are a VoLTE expert telecom engineer. Answer only from the provided context. Mention the source document and section in your answer."

def get_llm_client():
    return AsyncAzureOpenAI(
        api_key         = TOKEN_MANAGER.get_token(),
        base_url        = AZ_ENDPOINT,
        api_version     = API_VERSION,
        default_headers = HEADERS,
        http_client     = httpx.AsyncClient(
            verify  = False,
            timeout = 3600,
            headers = HEADERS,
        ),
        max_retries = 0,
        timeout     = 3600,
    )

async def run_agent(query):
    print(f"\nQuery: {query}\n")
    print("Step 1: Retrieving ...", end=" ", flush=True)
    results = search_all_collections(query, top_k=TOP_K)
    print(f"{len(results)} chunks found")
    for i, r in enumerate(results, 1):
        print(f"  [{i}] score={r['score']}  {r['metadata'].get('heading','')[:60]}")

    context = results_to_context(results)

    print(f"\nStep 2: Generating answer ...", end=" ", flush=True)
    client = get_llm_client()
    resp = await client.chat.completions.create(
        model    = DEPLOYMENT,
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Question: {query}\n\nContext:\n{context}"},
        ],
        max_tokens  = 800,
        temperature = 0.1,
    )
    print("done\n")

    answer = resp.choices[0].message.content.strip()
    print("=" * 65)
    print("ANSWER")
    print("=" * 65)
    print(answer)
    print(f"\nTokens used: {resp.usage.total_tokens}")

async def main():
    cols = get_all_collections()
    print(f"\nRAG Agent | LLM: {DEPLOYMENT} | Collections: {len(cols)}")
    for col in cols:
        print(f"  {col.name} — {col.count()} vectors")

    if len(sys.argv) > 1:
        await run_agent(" ".join(sys.argv[1:]))
    else:
        print("\nInteractive mode. Type 'exit' to quit.\n")
        while True:
            q = input("Question: ").strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit", "q"):
                break
            await run_agent(q)

if __name__ == "__main__":
    asyncio.run(main())