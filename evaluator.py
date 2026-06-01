"""
RAG Evaluator
=============
Automatically measures the accuracy of your RAG pipeline.

Metrics per question:
  - Faithfulness  : Is the answer grounded in retrieved chunks only?
  - Relevance     : Does the answer address the question?
  - Completeness  : Is anything important missing?

Each metric scored 0-10 by gpt-4o-mini-2-Intern.

Flow:
    test_questions.json
         ↓
    retriever  →  top-K chunks
         ↓
    agent LLM  →  answer
         ↓
    evaluator LLM  →  scores (faithfulness, relevance, completeness)
         ↓
    evaluation_report.json  +  printed summary

Usage:
    python evaluator.py                          # uses default test_questions.json
    python evaluator.py my_questions.json        # custom question file

Test file format (test_questions.json):
    [
      {
        "question": "What is VoLTE retainability?",
        "expected_answer": "optional reference answer for comparison"
      },
      ...
    ]

Requirements:
    pip install sentence-transformers chromadb openai httpx azure-identity
"""

import sys
import json
import time
import asyncio
from pathlib import Path
from datetime import datetime

import httpx
from openai import AsyncAzureOpenAI
from azure.identity import AzureCliCredential

from retriever import search_all_collections, results_to_context, get_all_collections


# ─────────────────────────────────────────────────────────────────────────────
# Azure Auth
# ─────────────────────────────────────────────────────────────────────────────

class AzureADTokenManager:
    def __init__(self, scope):
        self.scope      = scope
        self.credential = AzureCliCredential()
        self.token      = None
        self.expiry     = 0

    def get_token(self):
        now = time.time()
        if self.token is None or now >= self.expiry:
            t            = self.credential.get_token(self.scope)
            self.token   = t.token
            self.expiry  = t.expires_on - 60
        return self.token


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

TOKEN_MANAGER = AzureADTokenManager("https://management.azure.com/.default")

AZ_ENDPOINT   = "https://cognitive-solution-delivery-module.internal.ericsson.com/dev/llm-services/api/v1/llm/agen-chat"
DEPLOYMENT    = "gpt-4o-mini-2-Intern"
API_VERSION   = "2025-04-01-preview"
TOP_K         = 5

HEADERS = {
    "project-id":          "test",
    "app-name":            "test",
    "network-entity-id":   "test",
    "network-entity-name": "test",
    "env":                 "dev",
}

OUTPUT_DIR = Path("storage/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Default test questions file
DEFAULT_TEST_FILE = Path("test_questions.json")


# ─────────────────────────────────────────────────────────────────────────────
# LLM client
# ─────────────────────────────────────────────────────────────────────────────

def get_client() -> AsyncAzureOpenAI:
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


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Generate answer (same as agent.py)
# ─────────────────────────────────────────────────────────────────────────────

ANSWER_SYSTEM_PROMPT = """You are a VoLTE expert telecom engineer.
Answer the question based ONLY on the provided context.
Be concise and factual. Mention which section your answer comes from."""

async def generate_answer(query: str, context: str, client: AsyncAzureOpenAI) -> str:
    resp = await client.chat.completions.create(
        model       = DEPLOYMENT,
        messages    = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user",   "content": f"Question: {query}\n\nContext:\n{context}"},
        ],
        max_tokens  = 600,
        temperature = 0.1,
    )
    return resp.choices[0].message.content.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Evaluate answer
# ─────────────────────────────────────────────────────────────────────────────

EVAL_SYSTEM_PROMPT = """You are an expert RAG system evaluator.
You will evaluate an AI-generated answer against the retrieved context and the original question.

Score each metric from 0 to 10:
  - Faithfulness  : Is every claim in the answer supported by the context? (10 = fully grounded, 0 = hallucinated)
  - Relevance     : Does the answer directly address the question asked? (10 = perfectly on-topic, 0 = off-topic)
  - Completeness  : Does the answer cover the key points from the context? (10 = complete, 0 = major gaps)

Respond ONLY with valid JSON in this exact format:
{
  "faithfulness": <0-10>,
  "relevance": <0-10>,
  "completeness": <0-10>,
  "faithfulness_reason": "<one sentence>",
  "relevance_reason": "<one sentence>",
  "completeness_reason": "<one sentence>"
}"""


def build_eval_prompt(question: str, context: str, answer: str, expected: str = "") -> str:
    prompt = f"""Question:
{question}

Retrieved Context:
{context}

AI Generated Answer:
{answer}"""

    if expected:
        prompt += f"\n\nReference Answer (for comparison):\n{expected}"

    prompt += "\n\nEvaluate the AI Generated Answer using the scoring criteria."
    return prompt


async def evaluate_answer(
    question: str,
    context: str,
    answer: str,
    expected: str,
    client: AsyncAzureOpenAI,
) -> dict:
    """Call LLM to score the answer on 3 metrics. Returns scores dict."""
    try:
        resp = await client.chat.completions.create(
            model       = DEPLOYMENT,
            messages    = [
                {"role": "system", "content": EVAL_SYSTEM_PROMPT},
                {"role": "user",   "content": build_eval_prompt(question, context, answer, expected)},
            ],
            max_tokens  = 300,
            temperature = 0.0,   # deterministic scoring
        )

        raw = resp.choices[0].message.content.strip()

        # Strip markdown code fences if present
        raw = raw.replace("```json", "").replace("```", "").strip()

        scores = json.loads(raw)

        # Validate expected keys
        for key in ["faithfulness", "relevance", "completeness"]:
            if key not in scores:
                scores[key] = 0

        scores["overall"] = round(
            (scores["faithfulness"] + scores["relevance"] + scores["completeness"]) / 3, 1
        )

        return scores

    except Exception as e:
        return {
            "faithfulness":          0,
            "relevance":             0,
            "completeness":          0,
            "overall":               0,
            "faithfulness_reason":   "Evaluation failed",
            "relevance_reason":      "Evaluation failed",
            "completeness_reason":   str(e),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Full pipeline for one question
# ─────────────────────────────────────────────────────────────────────────────

async def evaluate_question(
    item: dict,
    idx: int,
    total: int,
    client: AsyncAzureOpenAI,
) -> dict:
    """
    Run full RAG + evaluation for one question.
    Returns complete result dict with answer, chunks, and scores.
    """
    question = item["question"]
    expected = item.get("expected_answer", "")

    print(f"\n[{idx}/{total}] {question[:70]}")

    # Step 1: Retrieve
    results = search_all_collections(question, top_k=TOP_K)
    context = results_to_context(results)

    sources = [
        f"{r['metadata'].get('source_document','')} | {r['metadata'].get('heading','')}"
        for r in results
    ]
    scores_retrieved = [r["score"] for r in results]

    # Step 2: Generate answer
    print(f"  Generating answer ...", end=" ", flush=True)
    answer = await generate_answer(question, context, client)
    print("done")

    # Step 3: Evaluate
    print(f"  Evaluating ...", end=" ", flush=True)
    scores = await evaluate_answer(question, context, answer, expected, client)
    print(f"done  →  F={scores['faithfulness']} R={scores['relevance']} C={scores['completeness']} Overall={scores['overall']}")

    return {
        "question":          question,
        "expected_answer":   expected,
        "generated_answer":  answer,
        "sources":           sources,
        "retrieval_scores":  scores_retrieved,
        "avg_retrieval_score": round(sum(scores_retrieved) / max(len(scores_retrieved), 1), 4),
        "chunks_retrieved":  len(results),
        "faithfulness":      scores["faithfulness"],
        "relevance":         scores["relevance"],
        "completeness":      scores["completeness"],
        "overall":           scores["overall"],
        "faithfulness_reason":   scores.get("faithfulness_reason", ""),
        "relevance_reason":      scores.get("relevance_reason", ""),
        "completeness_reason":   scores.get("completeness_reason", ""),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Default test questions (created if test_questions.json doesn't exist)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_QUESTIONS = [
    {
        "question": "What is VoLTE retainability?",
        "expected_answer": "VoLTE retainability measures the percentage of VoLTE calls that, once successfully connected, are completed normally by users hanging up as opposed to being dropped due to network issues."
    },
    {
        "question": "What is QCI 1 and why is it important for VoLTE?",
        "expected_answer": "QCI 1 is the QoS Class Identifier for conversational voice in LTE networks. It is the bearer used for VoLTE calls and is critical for measuring retainability."
    },
    {
        "question": "What causes abnormal E-RAB releases in VoLTE?",
        "expected_answer": "Abnormal E-RAB releases can be caused by radio link failures, handover failures, UE context loss, or network congestion."
    },
    {
        "question": "What is TTI bundling and how does it affect VoLTE?",
        "expected_answer": "TTI bundling is a feature that combines multiple Transmission Time Intervals to improve uplink coverage for VoLTE calls in poor signal conditions."
    },
    {
        "question": "What is the recommended fix for VoLTE retainability issues related to RRC re-establishment?",
        "expected_answer": "The recommended fix involves configuring RRC re-establishment parameters to handle multi-target scenarios and prevent unnecessary call drops."
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

async def main():

    # ── Load test questions ───────────────────────────────────────────────────
    if len(sys.argv) > 1:
        test_file = Path(sys.argv[1])
    else:
        test_file = DEFAULT_TEST_FILE

    if test_file.exists():
        questions = json.loads(test_file.read_text(encoding="utf-8"))
        print(f"\nLoaded {len(questions)} questions from {test_file}")
    else:
        questions = DEFAULT_QUESTIONS
        # Save default questions so user can edit them
        test_file.write_text(
            json.dumps(DEFAULT_QUESTIONS, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        print(f"\nNo test file found. Created {test_file} with {len(questions)} default questions.")
        print("Edit this file to add your own questions, then run again.\n")

    # ── Check collections ─────────────────────────────────────────────────────
    cols = get_all_collections()
    if not cols:
        print("No ChromaDB collections found. Run embedder.py first.")
        return

    print(f"\n{'='*65}")
    print(f"RAG Evaluator")
    print(f"{'='*65}")
    print(f"Questions        : {len(questions)}")
    print(f"Model            : {DEPLOYMENT}")
    print(f"Top-K retrieval  : {TOP_K}")
    print(f"Collections      : {[c.name for c in cols]}")
    print(f"{'='*65}")

    client  = get_client()
    results = []

    for i, item in enumerate(questions, 1):
        result = await evaluate_question(item, i, len(questions), client)
        results.append(result)

    # ── Aggregate scores ──────────────────────────────────────────────────────
    avg_faithfulness  = round(sum(r["faithfulness"]  for r in results) / len(results), 1)
    avg_relevance     = round(sum(r["relevance"]     for r in results) / len(results), 1)
    avg_completeness  = round(sum(r["completeness"]  for r in results) / len(results), 1)
    avg_overall       = round(sum(r["overall"]       for r in results) / len(results), 1)
    avg_retrieval     = round(sum(r["avg_retrieval_score"] for r in results) / len(results), 4)

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("EVALUATION SUMMARY")
    print(f"{'='*65}")
    print(f"\n  {'Question':<45} {'Faith':>5} {'Relev':>5} {'Comp':>5} {'Total':>6}")
    print(f"  {'-'*45} {'-'*5} {'-'*5} {'-'*5} {'-'*6}")
    for r in results:
        q = r["question"][:44]
        print(f"  {q:<45} {r['faithfulness']:>5} {r['relevance']:>5} {r['completeness']:>5} {r['overall']:>6}")

    print(f"\n{'─'*65}")
    print(f"  {'AVERAGE':<45} {avg_faithfulness:>5} {avg_relevance:>5} {avg_completeness:>5} {avg_overall:>6}")
    print(f"{'─'*65}")
    print(f"\n  Faithfulness   : {avg_faithfulness}/10  (answers grounded in context)")
    print(f"  Relevance      : {avg_relevance}/10  (answers address the question)")
    print(f"  Completeness   : {avg_completeness}/10  (answers cover key points)")
    print(f"  Retrieval Score: {avg_retrieval}    (embedding similarity, 1.0 = perfect)")
    print(f"\n  OVERALL RAG SCORE : {avg_overall} / 10")

    if avg_overall >= 8:
        print(f"\n  Excellent! Your RAG pipeline is performing very well.")
    elif avg_overall >= 6:
        print(f"\n  Good. Some room for improvement in chunking or prompts.")
    else:
        print(f"\n  Needs work. Consider adjusting chunk size or retrieval TOP_K.")

    # ── Save report ───────────────────────────────────────────────────────────
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = OUTPUT_DIR / f"eval_report_{timestamp}.json"

    report = {
        "timestamp":        timestamp,
        "model":            DEPLOYMENT,
        "top_k":            TOP_K,
        "total_questions":  len(questions),
        "avg_faithfulness": avg_faithfulness,
        "avg_relevance":    avg_relevance,
        "avg_completeness": avg_completeness,
        "avg_overall":      avg_overall,
        "avg_retrieval_score": avg_retrieval,
        "results":          results,
    }

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\n  Full report saved → {report_path}\n")


if __name__ == "__main__":
    asyncio.run(main())