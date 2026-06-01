"""
RAG Chat Interface — Agent Workflow Only
=========================================
Streamlit web app running the 4-agent pipeline:
  Retriever → Reranking → Reasoning → Answer → Validation

Run:
    streamlit run app.py

Requirements:
    pip install streamlit sentence-transformers chromadb openai httpx azure-identity
    pip install autogen-agentchat autogen-ext[openai]
"""

import time
import asyncio
import httpx
import streamlit as st
from azure.identity import AzureCliCredential

from retriever import results_to_context, get_all_collections
from phoenix_setup import init_phoenix, PhoenixSpan


# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title            = "VoLTE RAG Assistant",
    page_icon             = "📡",
    layout                = "wide",
    initial_sidebar_state = "expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

    .stApp { background-color: #0d1117; color: #e6edf3; }

    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    [data-testid="stChatMessage"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        margin-bottom: 8px;
    }
    [data-testid="stChatInput"] textarea {
        background-color: #161b22 !important;
        border: 1px solid #30363d !important;
        color: #e6edf3 !important;
    }
    .streamlit-expanderHeader {
        background-color: #1c2128 !important;
        border: 1px solid #30363d !important;
        border-radius: 6px !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 12px !important;
        color: #8b949e !important;
    }
    h1 {
        font-family: 'IBM Plex Mono', monospace !important;
        color: #58a6ff !important;
        font-size: 1.6rem !important;
    }
    h2, h3 { font-family: 'IBM Plex Mono', monospace !important; color: #e6edf3 !important; }

    .score-badge {
        display: inline-block; padding: 2px 10px; border-radius: 20px;
        font-size: 12px; font-family: 'IBM Plex Mono', monospace; font-weight: 600;
    }
    .score-high   { background-color: #1a4731; color: #3fb950; border: 1px solid #3fb950; }
    .score-medium { background-color: #3d2f00; color: #d29922; border: 1px solid #d29922; }
    .score-low    { background-color: #3d1414; color: #f85149; border: 1px solid #f85149; }

    .rerank-badge {
        display: inline-block; padding: 2px 8px; border-radius: 20px;
        font-size: 11px; font-family: 'IBM Plex Mono', monospace; font-weight: 400;
        background-color: #1c2840; color: #79c0ff; border: 1px solid #388bfd;
        margin-left: 4px;
    }

    .verdict-pass { color: #3fb950; font-weight: 600; font-family: 'IBM Plex Mono', monospace; }
    .verdict-fail { color: #f85149; font-weight: 600; font-family: 'IBM Plex Mono', monospace; }

    .agent-step {
        background: #161b22; border: 1px solid #30363d; border-radius: 6px;
        padding: 8px 12px; margin: 4px 0;
        font-family: 'IBM Plex Mono', monospace; font-size: 12px; color: #8b949e;
    }
    .stButton button {
        background-color: #21262d; color: #e6edf3;
        border: 1px solid #30363d; border-radius: 6px;
        font-family: 'IBM Plex Mono', monospace; font-size: 13px; width: 100%;
    }
    .stButton button:hover { background-color: #30363d; border-color: #58a6ff; }
    hr { border-color: #30363d; }
    .status-text { font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: #8b949e; }
</style>
""", unsafe_allow_html=True)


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
            t           = self.credential.get_token(self.scope)
            self.token  = t.token
            self.expiry = t.expires_on - 60
        return self.token


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

AZ_ENDPOINT = "https://cognitive-solution-delivery-module.internal.ericsson.com/dev/llm-services/api/v1/llm/agen-chat"
DEPLOYMENT  = "gpt-4o-mini-2-Intern"
API_VERSION = "2025-04-01-preview"

HEADERS = {
    "project-id":          "test",
    "app-name":            "test",
    "network-entity-id":   "test",
    "network-entity-name": "test",
    "env":                 "dev",
}


# ─────────────────────────────────────────────────────────────────────────────
# Cached resources
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_token_manager():
    init_phoenix()
    return AzureADTokenManager("https://management.azure.com/.default")

@st.cache_resource
def get_collections():
    try:
        return get_all_collections()
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Agent Workflow
# ─────────────────────────────────────────────────────────────────────────────

async def ask_rag_agent(query: str, top_k: int) -> dict:
    """Full 4-agent workflow from workflow.py."""
    try:
        from workflow import run_workflow
        result = await run_workflow(query)
        return result
    except ImportError:
        st.error("workflow.py not found. Make sure it is in the same folder.")
        return {"answer": "workflow.py not found.", "sources": [], "tokens": 0}
    except Exception as e:
        return {"answer": f"Workflow error: {e}", "sources": [], "tokens": 0}


def run_rag(query: str, top_k: int) -> dict:
    """Sync wrapper for agent workflow."""
    return asyncio.run(ask_rag_agent(query, top_k))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def score_badge(score: float) -> str:
    """Embedding similarity score badge (green/yellow/red)."""
    css = "score-high" if score >= 0.65 else "score-medium" if score >= 0.50 else "score-low"
    return f'<span class="score-badge {css}">{score:.2f}</span>'


def rerank_badge(rerank_score) -> str:
    """
    Cross-encoder rerank score badge (blue).
    rerank_score is a raw logit — can be negative or > 10.
    Shown as-is since it's only meaningful for relative ranking.
    """
    if rerank_score is None:
        return ""
    return f'<span class="rerank-badge">⚡ rerank: {rerank_score:.2f}</span>'


def verdict_badge(verdict: str) -> str:
    css  = "verdict-pass" if verdict == "PASS" else "verdict-fail"
    icon = "✅" if verdict == "PASS" else "❌"
    return f'<span class="{css}">{icon} {verdict}</span>'


def latency_bar(r: dict) -> str:
    lat   = r.get("latency", {})
    parts = [
        f'🔍 Retrieval + Rerank: {lat.get("retrieval_ms", 0)}ms',
        f'🧠 Reasoning: {lat.get("reasoning_ms", 0)}ms',
        f'✍️ Answer: {lat.get("answer_ms", 0)}ms',
        f'✅ Validation: {lat.get("validation_ms", 0)}ms',
        f'⚡ Total: {lat.get("total_ms", 0)}ms',
        f'🔤 Tokens: {r.get("tokens", 0)}',
    ]
    return ' &nbsp;|&nbsp; '.join(parts)


def render_sources(sources: list):
    """
    Render retrieved + reranked source chunks.
    Shows both embedding score (similarity) and rerank score (cross-encoder logit).
    """
    for i, src in enumerate(sources, 1):
        meta         = src["metadata"]
        source       = meta.get("source_document", "")
        heading      = meta.get("heading", "N/A")
        context      = meta.get("context", "")
        embed_score  = src.get("score", 0)
        rerank_score = src.get("rerank_score")   # None if not reranked

        st.markdown(
            f"**[{i}]** {score_badge(embed_score)}{rerank_badge(rerank_score)}"
            f" &nbsp; `{source}` › {heading}",
            unsafe_allow_html=True,
        )
        if context:
            st.caption(context)
        st.markdown(
            f'<div style="background:#0d1117;border:1px solid #30363d;border-radius:6px;'
            f'padding:10px;margin:6px 0;font-size:13px;color:#c9d1d9;">'
            f'{src["text"][:400]}{"..." if len(src["text"]) > 400 else ""}</div>',
            unsafe_allow_html=True,
        )


def render_agent_trace(result: dict):
    """Show agent steps, rerank scores, and validation scores from workflow result."""
    trace = result.get("trace", {})

    steps = [
        ("🔍 Retriever Agent  (ANN search + reranking)", trace.get("retriever_agent",  {})),
        ("🧠 Reasoning Agent",                           trace.get("reasoning_agent",  {})),
        ("✍️  Answer Agent",                             trace.get("answer_agent",     {})),
        ("✅ Validation Agent",                          trace.get("validation_agent", {})),
    ]

    st.markdown("**Agent Steps:**")
    for name, data in steps:
        if data:
            ms = data.get("latency_ms", 0)
            st.markdown(
                f'<div class="agent-step">{name} &nbsp; ⏱ {ms}ms</div>',
                unsafe_allow_html=True,
            )

    # Rerank scores from retriever trace
    retriever = trace.get("retriever_agent", {})
    top_rerank = retriever.get("top_rerank_scores", [])
    top_embed  = retriever.get("top_scores", [])
    if top_rerank:
        st.divider()
        st.markdown("**Rerank Scores (cross-encoder logits, top-5):**")
        cols = st.columns(len(top_rerank))
        for col, rs, es in zip(cols, top_rerank, top_embed):
            col.metric(
                label  = f"embed: {es}",
                value  = f"{rs:.2f}",
                help   = "Cross-encoder logit. Higher = more relevant. "
                         "Raw logit — not normalised to 0-1.",
            )

    # Validation scores
    val = trace.get("validation_agent", {})
    if val:
        st.divider()
        st.markdown("**Validation Scores:**")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Faithfulness",  f"{val.get('faithfulness_score', 0)}/10")
        col2.metric("Relevance",     f"{val.get('relevance_score', 0)}/10")
        col3.metric("Completeness",  f"{val.get('completeness_score', 0)}/10")
        col4.metric("Overall",       f"{val.get('overall_score', 0)}/10")

        verdict = val.get("verdict", "")
        if verdict:
            st.markdown(f"Verdict: {verdict_badge(verdict)}", unsafe_allow_html=True)

        feedback = val.get("feedback", "")
        if feedback:
            st.caption(f"💬 {feedback}")

        hallucinations = val.get("hallucinations", [])
        if hallucinations:
            st.warning(f"⚠️ Potential hallucinations: {', '.join(hallucinations)}")

    # Key facts from reasoning agent
    reasoning = trace.get("reasoning_agent", {})
    key_facts  = reasoning.get("key_facts", [])
    if key_facts:
        st.divider()
        st.markdown("**Key Facts extracted by Reasoning Agent:**")
        for fact in key_facts:
            st.markdown(f"- {fact}")


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📡 VoLTE RAG")
    st.divider()
    st.markdown('<p class="status-text">4-Agent Workflow Assistant</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="status-text">'
        '🤖 Retriever → Reranking → Reasoning → Answer → Validation'
        '</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    # Knowledge base info
    collections = get_collections()
    if collections:
        st.markdown("**Knowledge Base**")
        total_vectors = 0
        for col in collections:
            count = col.count()
            total_vectors += count
            st.markdown(
                f'<p class="status-text">📄 {col.name}<br>&nbsp;&nbsp;&nbsp;{count:,} chunks</p>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<p class="status-text">Total: {total_vectors:,} vectors</p>',
            unsafe_allow_html=True,
        )
    else:
        st.warning("No knowledge base found. Run embedder.py first.")

    st.divider()

    st.markdown("**Settings**")
    top_k        = st.slider("Chunks to retrieve (Top-K)", min_value=1, max_value=10, value=5)
    show_sources = st.toggle("Show retrieved chunks", value=True)
    show_trace   = st.toggle("Show agent trace",      value=True)

    st.divider()

    if st.button("🗑  Clear chat history"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown(
        '<p class="status-text">'
        'Model: gpt-4o-mini-2-Intern<br>'
        'Embeddings: all-MiniLM-L6-v2<br>'
        'Reranker: ms-marco-MiniLM-L-6-v2<br>'
        'Vector DB: ChromaDB'
        '</p>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main chat
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("# 📡 VoLTE RAG Assistant")
st.markdown(
    '<p class="status-text">'
    'Ask anything about VoLTE retainability, architecture, and optimization'
    '</p>',
    unsafe_allow_html=True,
)
st.divider()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            result = msg.get("result", {})

            if show_sources and result.get("sources"):
                with st.expander(f"📎 Retrieved chunks ({len(result['sources'])})"):
                    render_sources(result["sources"])

            if show_trace and result.get("trace"):
                with st.expander("🤖 Agent Workflow Trace"):
                    render_agent_trace(result)
            
            if result:
                st.markdown(
                    f'<p class="status-text">{latency_bar(result)}</p>',
                    unsafe_allow_html=True,
                )


# ─────────────────────────────────────────────────────────────────────────────
# Chat input
# ─────────────────────────────────────────────────────────────────────────────

if prompt := st.chat_input("Ask a question about VoLTE..."):

    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner(
            "Running 4-agent workflow "
            "(Retriever → Reranking → Reasoning → Answer → Validation)..."
        ):
            try:
                result = run_rag(prompt, top_k)
                answer = result.get("answer", "")
                # PRINT ONLY ONCE
                if result.get("filtered_chunks"):

                    print("\n" + "=" * 80)
                    print("🧠 FILTERED CHUNKS")
                    print("=" * 80)

                    for i, chunk in enumerate(result["filtered_chunks"], 1):

                        meta = chunk.get("metadata", {})

                        print(f"\n📄 Chunk {i}")
                        print("-" * 80)

                        print(f"ID           : {meta.get('chunk_id', 'N/A')}")
                        print(f"Source       : {meta.get('source_document', 'N/A')}")
                        print(f"Heading      : {meta.get('heading', 'N/A')}")

                        print("\nText Preview:")
                        print(chunk.get("text", "")[:300])

                        print("-" * 80)

                    print("=" * 80 + "\n")
                

                st.markdown(answer)

                if show_sources and result.get("sources"):
                    with st.expander(f"📎 Retrieved chunks ({len(result['sources'])})"):
                        render_sources(result["sources"])

                if show_trace and result.get("trace"):
                    with st.expander("🤖 Agent Workflow Trace", expanded=True):
                        render_agent_trace(result)

                st.markdown(
                    f'<p class="status-text">{latency_bar(result)}</p>',
                    unsafe_allow_html=True,
                )

                st.session_state.messages.append({
                    "role":    "assistant",
                    "content": answer,
                    "result":  result,
                })

            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant", "content": error_msg, "result": {}
                })