# ─────────────────────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────────────────────

import os
os.environ["AUTOGEN_DISABLE_TELEMETRY"] = "1"

import sys
import json
import time
import uuid
import asyncio
import logging
from pathlib import Path
from datetime import datetime

import httpx
from azure.identity import AzureCliCredential
from openai import AsyncAzureOpenAI

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import AzureOpenAIChatCompletionClient

from retriever import (
    search_all_collections,
    rerank_chunks,
    results_to_context,
    get_all_collections,
)

from phoenix_setup import (
    init_phoenix,
    PhoenixSpan,
    save_trace,
    RERANKER_QUERY,
    trace_rag_query,
    get_cumulative_tokens,
)

from prompts import (
    RETRIEVER_SYSTEM,
    RETRIEVER_PROMPT,
    REASONING_SYSTEM,
    REASONING_PROMPT,
    ANSWER_SYSTEM,
    ANSWER_PROMPT,
    VALIDATION_SYSTEM,
    VALIDATION_PROMPT,
)


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

LOG_DIR = Path("storage/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "workflow.log"),
        logging.StreamHandler(),
    ]
)

log = logging.getLogger("workflow")


# ─────────────────────────────────────────────────────────────────────────────
# Azure Auth
# ─────────────────────────────────────────────────────────────────────────────

class AzureADTokenManager:
    def __init__(self, scope: str):
        self.scope = scope
        self.credential = AzureCliCredential()
        self.token = None
        self.expiry = 0

    def get_token(self) -> str:
        now = time.time()
        if self.token is None or now >= self.expiry:
            t = self.credential.get_token(self.scope)
            self.token = t.token
            self.expiry = t.expires_on - 60
        return self.token


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

TOKEN_MANAGER = AzureADTokenManager(
    "https://management.azure.com/.default"
)

AZ_ENDPOINT = (
    "https://cognitive-solution-delivery-module.internal.ericsson.com/"
    "dev/llm-services/api/v1/llm/agen-chat"
)

DEPLOYMENT  = "gpt-4o-mini-2-Intern"
API_VERSION = "2025-04-01-preview"

TOP_K = 5

HEADERS = {
    "project-id":          "test",
    "app-name":            "test",
    "network-entity-id":   "test",
    "network-entity-name": "test",
    "env":                 "dev",
}

HTTP_CLIENT = httpx.AsyncClient(
    verify=False,
    timeout=3600,
    headers=HEADERS,
)

TRACE_DIR = Path("storage/traces")
TRACE_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Phoenix Init
# ─────────────────────────────────────────────────────────────────────────────

init_phoenix()


# ─────────────────────────────────────────────────────────────────────────────
# Model Client
# ─────────────────────────────────────────────────────────────────────────────

def get_model_client():
    return AzureOpenAIChatCompletionClient(
        model=DEPLOYMENT,
        azure_endpoint=AZ_ENDPOINT,
        api_key=TOKEN_MANAGER.get_token(),
        api_version=API_VERSION,
        http_client=HTTP_CLIENT,
        model_capabilities={
            "vision": False,
            "function_calling": True,
            "json_output": True,
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# JSON Helper
# ─────────────────────────────────────────────────────────────────────────────

def parse_json_safe(text: str) -> dict:

    text = text.strip()
    text = text.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end   = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except Exception:
                pass

    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Retriever Agent
# ─────────────────────────────────────────────────────────────────────────────

async def run_retriever_agent(
    query: str,
    collections: list,
    model_client,
    trace: dict,
):
    log.info(f"[RetrieverAgent] Query: {query}")

    t0 = time.time()

    agent = AssistantAgent(
        name="RetrieverAgent",
        model_client=model_client,
        system_message=RETRIEVER_SYSTEM,
    )

    col_names = [c.name for c in collections]

    prompt = RETRIEVER_PROMPT.format(
        query=query,
        collections=json.dumps(col_names),
    )

    try:
        response  = await agent.run(task=prompt)
        plan_text = response.messages[-1].content
        plan      = parse_json_safe(plan_text)

    except Exception:
        log.exception("RetrieverAgent failed")
        return {
            "plan": {},
            "chunks": [],
            "candidates": [],
            "chunk_count": 0,
            "retrieval_ms": 0,
        }

    top_k = plan.get("top_k", TOP_K)

    # ANN Retrieval
    with PhoenixSpan("retrieval", span_kind="RETRIEVER", query=query) as px_ret:

        candidates = search_all_collections(
            query,
            top_k=top_k,
            fetch_multiplier=3,
        )

        px_ret.set_chunks(candidates)
        px_ret.set_attribute("plan_top_k", top_k)
        px_ret.set_attribute("key_concepts", str(plan.get("key_concepts", [])))
        px_ret.set_attribute("candidates", len(candidates))

    # Reranking
    with PhoenixSpan("reranking", span_kind="CHAIN", query=query) as px_rerank:

        reranked = rerank_chunks(query, candidates, top_k=top_k)

        px_rerank.set_rerank(candidates, reranked)
        px_rerank.set_attribute(RERANKER_QUERY, query)
        px_rerank.set_attribute("component", "reranker")
        px_rerank.set_attribute(
            "reranker_model",
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
        )

    retrieval_ms = round((time.time() - t0) * 1000)

    trace["retriever_agent"] = {
        "plan":              plan,
        "candidate_count":   len(candidates),
        "reranked_count":    len(reranked),
        "latency_ms":        retrieval_ms,
        "top_scores":        [round(c["score"], 4) for c in reranked[:5]],
        "top_rerank_scores": [round(c.get("rerank_score", 0), 4) for c in reranked[:5]],
    }

    return {
        "plan":         plan,
        "chunks":       reranked,
        "candidates":   candidates,
        "chunk_count":  len(reranked),
        "retrieval_ms": retrieval_ms,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Reasoning Agent
# ─────────────────────────────────────────────────────────────────────────────

async def run_reasoning_agent(
    query: str,
    chunks: list,
    model_client,
    trace: dict,
):
    log.info("[ReasoningAgent] Running")

    t0 = time.time()

    agent = AssistantAgent(
        name="ReasoningAgent",
        model_client=model_client,
        system_message=REASONING_SYSTEM,
    )

    chunk_summary = "\n\n".join([
        f"[Chunk {i+1}] "
        f"ID={c['metadata']['chunk_id']} | "
        f"Score={c['score']:.4f} | "
        f"RerankScore={c.get('rerank_score', 'N/A')} | "
        f"Source={c['metadata'].get('source_document', '')} | "
        f"Heading={c['metadata'].get('heading', '')}\n"
        f"Text: {c['text'][:300]}..."
        for i, c in enumerate(chunks[:10])
    ])

    prompt = REASONING_PROMPT.format(query=query, chunks=chunk_summary)

    try:
        response       = await agent.run(task=prompt)
        reasoning_text = response.messages[-1].content
        reasoning      = parse_json_safe(reasoning_text)

    except Exception:
        log.exception("ReasoningAgent failed")
        reasoning = {}

    relevant_ids = set(reasoning.get("relevant_chunk_ids", []))

    if relevant_ids:
        filtered_chunks = [
            c for c in chunks
            if c["metadata"]["chunk_id"] in relevant_ids
        ]
    else:
        filtered_chunks = chunks[:TOP_K]

    if len(filtered_chunks) < TOP_K:
        filtered_chunks = chunks[:TOP_K]

    
    key_facts    = reasoning.get("key_facts", [])
    reasoning_ms = round((time.time() - t0) * 1000)

    with PhoenixSpan("reasoning", span_kind="CHAIN", query=query) as px_span:
        px_span.set_attribute("input_chunks",    len(chunks))
        px_span.set_attribute("filtered_chunks", len(filtered_chunks))
        px_span.set_attribute("key_facts_count", len(key_facts))
        px_span.set_attribute("latency_ms",      reasoning_ms)
        px_span.set_output(
            f"Filtered {len(chunks)} -> {len(filtered_chunks)} chunks | "
            f"{len(key_facts)} key facts extracted"
        )

    trace["reasoning_agent"] = {
        "filtered_count": len(filtered_chunks),
        "key_facts":      key_facts,
        "latency_ms":     reasoning_ms,
    }

    return {
        "filtered_chunks": filtered_chunks,
        "key_facts":       key_facts,
        "reasoning_ms":    reasoning_ms,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Answer Agent
# ─────────────────────────────────────────────────────────────────────────────

async def run_answer_agent(
    query: str,
    filtered_chunks: list,
    key_facts: list,
    trace: dict,
):
    log.info("[AnswerAgent] Running")

    t0 = time.time()

    context = results_to_context(filtered_chunks)

    facts_str = (
        "\n".join(f"- {f}" for f in key_facts)
        if key_facts
        else "None"
    )

    user_prompt = ANSWER_PROMPT.format(
        query=query,
        key_facts=facts_str,
        context=context,
    )

    client = AsyncAzureOpenAI(
        api_key=TOKEN_MANAGER.get_token(),
        azure_endpoint=AZ_ENDPOINT,
        api_version=API_VERSION,
        default_headers=HEADERS,
        http_client=HTTP_CLIENT,
        max_retries=0,
        timeout=3600,
    )

    response = await client.chat.completions.create(
        model=DEPLOYMENT,
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=2000,
        temperature=0.1,
    )

    answer    = response.choices[0].message.content.strip()
    tokens    = response.usage.total_tokens if response.usage else 0
    answer_ms = round((time.time() - t0) * 1000)

    with PhoenixSpan("llm_answer", span_kind="LLM", query=query) as px_span:
        px_span.set_llm(user_prompt, answer, tokens=tokens)   # increments _cumulative_tokens
        px_span.set_attribute("latency_ms", answer_ms)

    trace["answer_agent"] = {
        "tokens":     tokens,
        "latency_ms": answer_ms,
    }

    return {
        "answer":    answer,
        "answer_ms": answer_ms,
        "tokens":    tokens,
        "sources":   filtered_chunks,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Validation Agent
# ─────────────────────────────────────────────────────────────────────────────

async def run_validation_agent(
    query: str,
    answer: str,
    chunks: list,
    model_client,
    trace: dict,
):
    log.info("[ValidationAgent] Running")

    t0 = time.time()

    agent = AssistantAgent(
        name="ValidationAgent",
        model_client=model_client,
        system_message=VALIDATION_SYSTEM,
    )

    context = results_to_context(chunks[:3])

    prompt = VALIDATION_PROMPT.format(
        query=query,
        answer=answer,
        context=context,
    )

    try:
        response        = await agent.run(task=prompt)
        validation_text = response.messages[-1].content
        validation      = parse_json_safe(validation_text)

    except Exception:
        log.exception("ValidationAgent failed")
        validation = {
            "verdict":            "FAIL",
            "overall_score":      0,
            "faithfulness_score": 0,
            "relevance_score":    0,
            "completeness_score": 0,
            "hallucinations":     ["Validation failed"],
            "feedback":           "Validation agent crashed",
        }

    validation_ms = round((time.time() - t0) * 1000)
    verdict       = validation.get("verdict", "FAIL")
    overall       = validation.get("overall_score", 0)

    with PhoenixSpan("validation", span_kind="CHAIN", query=query) as px_span:
        px_span.set_scores({
            "faithfulness": validation.get("faithfulness_score", 0),
            "relevance":    validation.get("relevance_score", 0),
            "completeness": validation.get("completeness_score", 0),
            "overall":      overall,
        })
        px_span.set_attribute("verdict",    verdict)
        px_span.set_attribute("latency_ms", validation_ms)

    trace["validation_agent"] = validation

    return {
        "verdict":       verdict,
        "scores":        validation,
        "validation_ms": validation_ms,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Workflow
# ─────────────────────────────────────────────────────────────────────────────

@trace_rag_query
async def run_workflow(query: str):

    query_id    = str(uuid.uuid4())[:8]
    total_start = time.time()

    trace = {
        "query_id":  query_id,
        "query":     query,
        "timestamp": datetime.now().isoformat(),
    }

    collections  = get_all_collections()
    model_client = get_model_client()

    # Retriever
    retriever_result = await run_retriever_agent(
        query, collections, model_client, trace
    )

    chunks = retriever_result["chunks"]

    if not chunks:
        return {
            "answer":  "No relevant information found.",
            "sources": [],
            "trace":   trace,
        }

    # Reasoning
    reasoning_result = await run_reasoning_agent(
        query, chunks, model_client, trace
    )

    # Answer
    answer_result = await run_answer_agent(
        query,
        reasoning_result["filtered_chunks"],
        reasoning_result["key_facts"],
        trace,
    )

    # Validation
    validation_result = await run_validation_agent(
        query,
        answer_result["answer"],
        reasoning_result["filtered_chunks"],
        model_client,
        trace,
    )

    total_ms = round((time.time() - total_start) * 1000)

    latency = {
        "retrieval_ms":  retriever_result["retrieval_ms"],
        "reasoning_ms":  reasoning_result["reasoning_ms"],
        "answer_ms":     answer_result["answer_ms"],
        "validation_ms": validation_result["validation_ms"],
        "total_ms":      total_ms,
    }

    trace["latency"] = latency

    trace_path = TRACE_DIR / f"trace_{query_id}.json"
    trace_path.write_text(
        json.dumps(trace, indent=2, ensure_ascii=False)
    )

    save_trace(trace)

    return {
        "query_id":   query_id,
        "query":      query,
        "answer":     answer_result["answer"],
        "verdict":    validation_result["verdict"],
        "scores":     validation_result["scores"],
        "sources":    answer_result["sources"],
        "filtered_chunks": reasoning_result["filtered_chunks"],
        "tokens":     get_cumulative_tokens(),   # total across all LLM calls
        "latency":    latency,
        "trace":      trace,
        "trace_path": str(trace_path),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

async def main():
    init_phoenix()
    collections = get_all_collections()

    if not collections:
        print("No collections found.")
        return

    if len(sys.argv) > 1:
        query  = " ".join(sys.argv[1:])
        result = await run_workflow(query)
        print("\n")
        print(result["answer"])

    else:
        while True:
            query = input("\nQuestion: ").strip()
            if query.lower() in ("exit", "quit", "q"):
                break
            result = await run_workflow(query)
            print("\n")
            print(result["answer"])


# ─────────────────────────────────────────────────────────────────────────────
# Entry
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        asyncio.run(HTTP_CLIENT.aclose())