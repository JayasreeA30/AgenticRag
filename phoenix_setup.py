"""
Arize Phoenix Setup — Local Server
====================================
Fixed version:
  - ONE root span per query (rag_pipeline) containing all child spans
  - Includes retrieval + reranking + reasoning + answer + validation spans
  - Filters out AutoGen's internal invoke_agent / create_agent spans
  - Uses OpenInference semantic conventions for input/output
  - input/output columns populated correctly in Phoenix UI

Expected span tree per query:
  rag_pipeline        (root, CHAIN)
  ├── retrieval       (RETRIEVER)
  ├── reranking       (CHAIN)
  ├── llm_retriever   (LLM)
  ├── reasoning       (LLM)
  ├── llm_answer      (LLM)
  └── validation      (LLM)

Token accumulation:
  - _cumulative_tokens is reset to 0 at the start of every query
  - set_llm() increments it for every LLM span (retriever, reasoning, answer, validation)
  - trace_rag_query writes the final total to the root span in its finally block
  - get_cumulative_tokens() lets workflow.py surface the total in the return dict
"""

import os
import json
import time
import uuid
from pathlib import Path
from functools import wraps


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

PHOENIX_HOST  = "localhost"
PHOENIX_PORT  = 6006
PHOENIX_URL   = f"http://{PHOENIX_HOST}:{PHOENIX_PORT}"
OTLP_ENDPOINT = f"{PHOENIX_URL}/v1/traces"
PROJECT_NAME  = "volte-rag-pipeline"

TRACE_DIR = Path("storage/traces")
TRACE_DIR.mkdir(parents=True, exist_ok=True)

AUTOGEN_BLOCKED_PREFIXES = (
    "invoke_agent",
    "create_agent",
    "AutoGen",
    "AgentChat",
)


# ─────────────────────────────────────────────────────────────────────────────
# OTEL + OpenInference imports
# ─────────────────────────────────────────────────────────────────────────────

try:
    from opentelemetry import trace, context as otel_context
    from opentelemetry.trace import Status, StatusCode
    from opentelemetry.context import attach, detach
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        SpanExporter,
        SpanExportResult,
    )
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    SPAN_INPUT_VALUE        = "input.value"
    SPAN_OUTPUT_VALUE       = "output.value"
    SPAN_INPUT_MIME_TYPE    = "input.mime_type"
    SPAN_OUTPUT_MIME_TYPE   = "output.mime_type"

    LLM_INPUT_MESSAGES      = "llm.input_messages"
    LLM_OUTPUT_MESSAGES     = "llm.output_messages"
    LLM_TOKEN_COUNT_TOTAL   = "llm.token_count.total"
    LLM_MODEL_NAME          = "llm.model_name"

    RETRIEVAL_DOCUMENTS     = "retrieval.documents"

    RERANKER_INPUT_DOCS     = "reranker.input_documents"
    RERANKER_OUTPUT_DOCS    = "reranker.output_documents"
    RERANKER_QUERY          = "reranker.query"

    DOCUMENT_CONTENT        = "document.content"
    DOCUMENT_ID             = "document.id"
    DOCUMENT_SCORE          = "document.score"

    OPENINFERENCE_SPAN_KIND = "openinference.span.kind"

    PHOENIX_AVAILABLE = True

except ImportError:
    PHOENIX_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Globals
# ─────────────────────────────────────────────────────────────────────────────

_tracer            = None
_provider          = None
_phoenix_connected = False
_active_root_ctx   = None
_cumulative_tokens = 0          # accumulates across all set_llm() calls in one query


# ─────────────────────────────────────────────────────────────────────────────
# Token counter helpers
# ─────────────────────────────────────────────────────────────────────────────

def reset_token_counter():
    """Call at the start of each query to clear the running total."""
    global _cumulative_tokens
    _cumulative_tokens = 0


def get_cumulative_tokens() -> int:
    return _cumulative_tokens


# ─────────────────────────────────────────────────────────────────────────────
# OpenInference flat-index helpers
#
# Phoenix reads span attributes using the OpenInference convention where lists
# of objects are stored as individually indexed scalar attributes:
#
#   retrieval.documents.0.document.id      = "abc"
#   retrieval.documents.0.document.content = "some text"
#   retrieval.documents.0.document.score   = 0.95
#   retrieval.documents.1.document.id      = "def"
#   ...
#
# Neither a raw Python list nor a json.dumps() string is accepted — the UI
# JavaScript does attribute[key][index].field lookups, not JSON.parse().
# ─────────────────────────────────────────────────────────────────────────────

def _set_documents(span, prefix: str, docs: list):
    """
    Write a list of document dicts as flat indexed span attributes.

    Expected dict keys: document.id, document.content, document.score
    Prefix examples  : "retrieval.documents"
                       "reranker.input_documents"
                       "reranker.output_documents"
    """
    for i, doc in enumerate(docs):
        for field, value in doc.items():
            span.set_attribute(f"{prefix}.{i}.{field}", value)


def _set_messages(span, prefix: str, messages: list):
    """
    Write a list of message dicts as flat indexed span attributes.

    Expected dict keys: message.role, message.content
    Prefix examples  : "llm.input_messages"
                       "llm.output_messages"
    """
    for i, msg in enumerate(messages):
        for field, value in msg.items():
            span.set_attribute(f"{prefix}.{i}.{field}", value)


# ─────────────────────────────────────────────────────────────────────────────
# Filtering Exporter
# ─────────────────────────────────────────────────────────────────────────────

class FilteringSpanExporter(SpanExporter):

    def __init__(self, inner_exporter: SpanExporter):
        self.inner = inner_exporter

    def export(self, spans):
        filtered = [
            s for s in spans
            if not any(s.name.startswith(p) for p in AUTOGEN_BLOCKED_PREFIXES)
        ]
        if not filtered:
            return SpanExportResult.SUCCESS
        return self.inner.export(filtered)

    def shutdown(self):
        self.inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000):
        return self.inner.force_flush(timeout_millis)


# ─────────────────────────────────────────────────────────────────────────────
# Initialize Phoenix
# ─────────────────────────────────────────────────────────────────────────────

def init_phoenix():

    global _tracer, _provider, _phoenix_connected

    if not PHOENIX_AVAILABLE:
        print("[Phoenix] Not installed.")
        return False

    if _phoenix_connected:
        return True

    os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = PHOENIX_URL

    try:
        _provider = TracerProvider()

        raw_exporter      = OTLPSpanExporter(endpoint=OTLP_ENDPOINT)
        filtered_exporter = FilteringSpanExporter(raw_exporter)
        processor         = BatchSpanProcessor(filtered_exporter)

        _provider.add_span_processor(processor)
        trace.set_tracer_provider(_provider)

        _tracer = trace.get_tracer(PROJECT_NAME)

        _phoenix_connected = True

        print(f"[Phoenix] Connected -> {PHOENIX_URL}")
        print(f"[Phoenix] Project   : {PROJECT_NAME}")
        return True

    except Exception as e:
        print(f"[Phoenix] Failed to connect: {e}")
        return False


def is_connected():
    return _phoenix_connected


# ─────────────────────────────────────────────────────────────────────────────
# Root Trace Decorator
# ─────────────────────────────────────────────────────────────────────────────

def trace_rag_query(func):

    @wraps(func)
    async def wrapper(query: str, *args, **kwargs):

        global _active_root_ctx, _cumulative_tokens

        if not _tracer:
            return await func(query, *args, **kwargs)

        root_span = _tracer.start_span("rag_pipeline")
        root_ctx  = trace.set_span_in_context(root_span)
        token     = attach(root_ctx)

        _active_root_ctx   = otel_context.get_current()
        _cumulative_tokens = 0   # reset for this query

        root_span.set_attribute(OPENINFERENCE_SPAN_KIND, "CHAIN")
        root_span.set_attribute(SPAN_INPUT_VALUE,        query)
        root_span.set_attribute(SPAN_INPUT_MIME_TYPE,    "text/plain")
        root_span.set_attribute("pipeline",              PROJECT_NAME)

        try:
            result = await func(query, *args, **kwargs)

            answer = result.get("answer", "")
            root_span.set_attribute(SPAN_OUTPUT_VALUE,     answer[:500])
            root_span.set_attribute(SPAN_OUTPUT_MIME_TYPE, "text/plain")
            root_span.set_attribute("verdict",             result.get("verdict", ""))
            root_span.set_attribute(
                "overall_score",
                result.get("scores", {}).get("overall_score", 0),
            )
            root_span.set_attribute(
                "total_ms",
                result.get("latency", {}).get("total_ms", 0),
            )
            root_span.set_status(Status(StatusCode.OK))
            return result

        except Exception as e:
            root_span.set_attribute(SPAN_OUTPUT_VALUE, f"ERROR: {e}")
            root_span.set_status(Status(StatusCode.ERROR, str(e)))
            raise

        finally:
            # Write accumulated total across all LLM calls to root span
            root_span.set_attribute(LLM_TOKEN_COUNT_TOTAL, _cumulative_tokens)
            detach(token)
            root_span.end()
            _active_root_ctx = None

            if _provider and hasattr(_provider, "force_flush"):
                _provider.force_flush()

    return wrapper


# ─────────────────────────────────────────────────────────────────────────────
# PhoenixSpan
# ─────────────────────────────────────────────────────────────────────────────

class PhoenixSpan:

    def __init__(self, name: str, span_kind: str = "CHAIN", **attributes):
        self.name        = name
        self.span_kind   = span_kind
        self.attributes  = attributes
        self.span        = None
        self._ctx_token  = None
        self.start_time  = time.time()

    def __enter__(self):

        if _tracer:
            if _active_root_ctx is not None:
                self._ctx_token = attach(_active_root_ctx)

            self.span = _tracer.start_span(self.name)
            self.span.set_attribute(OPENINFERENCE_SPAN_KIND, self.span_kind)

            query = self.attributes.get("query", "")
            if query:
                self.span.set_attribute(SPAN_INPUT_VALUE,     query)
                self.span.set_attribute(SPAN_INPUT_MIME_TYPE, "text/plain")

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):

        elapsed_ms = round((time.time() - self.start_time) * 1000)

        if self.span:
            self.span.set_attribute("latency_ms", elapsed_ms)

            if exc_type:
                self.span.set_status(Status(StatusCode.ERROR, str(exc_val)))
            else:
                self.span.set_status(Status(StatusCode.OK))

            if self._ctx_token is not None:
                detach(self._ctx_token)
                self._ctx_token = None

            self.span.end()

    # ─────────────────────────────────────────────────────────────────────

    def set_attribute(self, key, value):
        if self.span:
            self.span.set_attribute(key, value)

    def set_output(self, value: str):
        if self.span:
            self.span.set_attribute(SPAN_OUTPUT_VALUE,     value)
            self.span.set_attribute(SPAN_OUTPUT_MIME_TYPE, "text/plain")

    # ─────────────────────────────────────────────────────────────────────

    def set_chunks(self, chunks: list):
        """
        Write retrieved documents using OpenInference flat indexed attributes.

        Phoenix reads:  retrieval.documents.{i}.document.id
                        retrieval.documents.{i}.document.content
                        retrieval.documents.{i}.document.score
        """
        docs = [
            {
                "document.id":      str(c["metadata"]["chunk_id"]),
                "document.content": c["text"][:300],
                "document.score":   round(c["score"], 4),
            }
            for c in chunks[:10]
        ]

        if self.span:
            _set_documents(self.span, RETRIEVAL_DOCUMENTS, docs)

        self.set_output(f"Retrieved {len(chunks)} chunks")

    # ─────────────────────────────────────────────────────────────────────

    def set_rerank(self, original: list, reranked: list):
        """
        Write reranker documents using OpenInference flat indexed attributes.

        Phoenix reads:  reranker.input_documents.{i}.document.id  etc.
                        reranker.output_documents.{i}.document.id etc.
        """
        if self.span:

            input_docs = [
                {
                    "document.id":      str(c["metadata"]["chunk_id"]),
                    "document.score":   round(c["score"], 4),
                    "document.content": c["text"][:300],
                }
                for c in original[:10]
            ]

            output_docs = [
                {
                    "document.id":      str(c["metadata"]["chunk_id"]),
                    "document.score":   round(c.get("rerank_score", 0), 4),
                    "document.content": c["text"][:300],
                }
                for c in reranked[:10]
            ]

            _set_documents(self.span, RERANKER_INPUT_DOCS,  input_docs)
            _set_documents(self.span, RERANKER_OUTPUT_DOCS, output_docs)

        self.set_output(f"Re-ranked {len(original)} -> {len(reranked)} chunks")

    # ─────────────────────────────────────────────────────────────────────

    def set_llm(self, prompt: str, response: str, tokens: int = 0):
        """
        Write LLM messages using OpenInference flat indexed attributes
        and increment the module-level cumulative token counter.

        Phoenix reads:  llm.input_messages.{i}.message.role
                        llm.input_messages.{i}.message.content
                        llm.output_messages.{i}.message.role
                        llm.output_messages.{i}.message.content
        """
        if self.span:

            _set_messages(
                self.span,
                LLM_INPUT_MESSAGES,
                [{"message.role": "user", "message.content": prompt[:1000]}],
            )

            _set_messages(
                self.span,
                LLM_OUTPUT_MESSAGES,
                [{"message.role": "assistant", "message.content": response[:1000]}],
            )

            self.span.set_attribute(LLM_TOKEN_COUNT_TOTAL,   tokens)
            self.span.set_attribute(LLM_MODEL_NAME,          "gpt-4o-mini-2-Intern")
            self.span.set_attribute(OPENINFERENCE_SPAN_KIND, "LLM")

            self.span.set_attribute(SPAN_INPUT_VALUE,        prompt[:500])
            self.span.set_attribute(SPAN_OUTPUT_VALUE,       response[:500])
            self.span.set_attribute(SPAN_INPUT_MIME_TYPE,    "text/plain")
            self.span.set_attribute(SPAN_OUTPUT_MIME_TYPE,   "text/plain")

        # Always accumulate, even if span is None
        global _cumulative_tokens
        _cumulative_tokens += tokens

    # ─────────────────────────────────────────────────────────────────────

    def set_scores(self, scores: dict):
        for k, v in scores.items():
            self.set_attribute(f"eval.{k}", v)

        self.set_output(" | ".join(f"{k}={v}" for k, v in scores.items()))


# ─────────────────────────────────────────────────────────────────────────────
# Save Trace
# ─────────────────────────────────────────────────────────────────────────────

def save_trace(trace_data: dict) -> Path:

    query_id   = trace_data.get("query_id", str(uuid.uuid4())[:8])
    trace_path = TRACE_DIR / f"trace_{query_id}.json"

    trace_path.write_text(
        json.dumps(trace_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return trace_path


# ─────────────────────────────────────────────────────────────────────────────
# Test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("\nTesting Phoenix setup...\n")

    ok = init_phoenix()

    if ok and _tracer:

        import phoenix_setup as _self

        root_span = _tracer.start_span("rag_pipeline")
        root_ctx  = trace.set_span_in_context(root_span)
        token     = attach(root_ctx)
        _self._active_root_ctx   = otel_context.get_current()
        _self._cumulative_tokens = 0

        dummy_chunks = [
            {
                "metadata": {"chunk_id": f"chunk_{i}"},
                "text":     f"Chunk {i} content for testing the flat attribute encoding",
                "score":    round(0.9 - i * 0.1, 4),
            }
            for i in range(5)
        ]

        with PhoenixSpan("retrieval", span_kind="RETRIEVER", query="test query") as s:
            s.set_chunks(dummy_chunks)
            time.sleep(0.05)

        with PhoenixSpan("reranking", span_kind="CHAIN", query="test query") as s:
            reranked = dummy_chunks[:3]
            for i, c in enumerate(reranked):
                c["rerank_score"] = round(0.98 - i * 0.1, 4)
            s.set_rerank(dummy_chunks, reranked)
            s.set_attribute("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
            time.sleep(0.05)

        with PhoenixSpan("llm_retriever", span_kind="LLM", query="test query") as s:
            s.set_llm(
                prompt="Plan retrieval for: What is VoLTE?",
                response='{"top_k": 5, "key_concepts": ["VoLTE"]}',
                tokens=120,
            )
            time.sleep(0.05)

        with PhoenixSpan("reasoning", span_kind="LLM", query="test query") as s:
            s.set_llm(
                prompt="Reason over chunks for: What is VoLTE?",
                response='{"relevant_chunk_ids": ["chunk_0"], "key_facts": ["VoLTE is Voice over LTE"]}',
                tokens=210,
            )
            time.sleep(0.05)

        with PhoenixSpan("llm_answer", span_kind="LLM", query="test query") as s:
            s.set_llm(
                prompt="What is VoLTE?",
                response="VoLTE means Voice over LTE.",
                tokens=320,
            )
            time.sleep(0.05)

        with PhoenixSpan("validation", span_kind="LLM", query="test query") as s:
            s.set_llm(
                prompt="Validate this answer about VoLTE.",
                response='{"verdict": "PASS", "overall_score": 0.9}',
                tokens=180,
            )
            s.set_scores({
                "faithfulness": 0.9,
                "relevance":    0.85,
                "completeness": 0.8,
                "overall":      0.85,
            })
            time.sleep(0.05)

        root_span.set_attribute(LLM_TOKEN_COUNT_TOTAL, _self._cumulative_tokens)
        detach(token)
        root_span.end()
        _self._active_root_ctx = None

        if _provider:
            _provider.force_flush()

        print(f"\nSUCCESS  (cumulative tokens: {_self._cumulative_tokens})")
        print(f"Expected : {120 + 210 + 320 + 180}")
        print(f"Open Phoenix UI: {PHOENIX_URL}\n")