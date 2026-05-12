import re
import textwrap
from pathlib import Path
from typing import List, Tuple

import streamlit as st

st.set_page_config(
    page_title="RAG Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    from rag_search import RAGSearchEngine
except ModuleNotFoundError:
    st.error(
        "**rag_search.py not found.**  "
        "Place `rag_search.py` in the same folder as `app.py` and restart."
    )
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* cards */
.hit-card {
    border: 1px solid #e0e0e0;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
    background: #fafafa;
    line-height: 1.6;
}
.hit-card:hover { border-color: #aaa; background: #f4f4f4; }

/* score badge */
.badge-score {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 99px;
    margin-right: 6px;
}
.badge-sim  { background: #dbeafe; color: #1d4ed8; }
.badge-sem  { background: #ede9fe; color: #5b21b6; }

/* source pill */
.badge-src {
    display: inline-block;
    font-size: 0.68rem;
    background: #f3f4f6;
    color: #374151;
    border: 1px solid #d1d5db;
    padding: 1px 7px;
    border-radius: 99px;
}

/* hit text */
.hit-text { font-size: 0.9rem; color: #111; margin-top: 6px; }

/* section headers */
.section-header {
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 4px 0 6px 0;
    margin-bottom: 4px;
}
.header-sim { color: #1d4ed8; border-bottom: 2px solid #bfdbfe; }
.header-sem { color: #5b21b6; border-bottom: 2px solid #ddd6fe; }

/* stat boxes */
.stat-box {
    text-align: center;
    padding: 10px 4px;
    border-radius: 8px;
    background: #f9fafb;
    border: 1px solid #e5e7eb;
}
.stat-num  { font-size: 1.6rem; font-weight: 700; color: #111; }
.stat-label{ font-size: 0.72rem; color: #6b7280; margin-top: 2px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────
def _init_state() -> None:
    if "engine" not in st.session_state:
        st.session_state.engine = RAGSearchEngine(show_progress_bar=False)
    if "chunks" not in st.session_state:
        # List of (chunk_text, source_filename, chunk_index_in_file)
        st.session_state.chunks: List[Tuple[str, str, int]] = []
    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files: List[str] = []

_init_state()


# ─────────────────────────────────────────────────────────────────────────────
# Chunking helpers
# ─────────────────────────────────────────────────────────────────────────────
def _clean_markdown(text: str) -> str:
    """Strip common Markdown syntax so chunks read as plain prose."""
    # Remove fenced code blocks
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    # Remove inline code
    text = re.sub(r"`[^`]+`", "", text)
    # Remove images
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    # Convert links to label only
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove heading markers but keep text
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic markers
    text = re.sub(r"(\*{1,3}|_{1,3})(.*?)\1", r"\2", text)
    # Remove horizontal rules
    text = re.sub(r"^[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)
    return text


def _split_into_chunks(
    text: str,
    is_markdown: bool,
    max_chars: int = 600,
    overlap_chars: int = 80,
) -> List[str]:
    """
    Split text into chunks:
      1. Primary split on blank lines (paragraphs / markdown sections).
      2. Any paragraph longer than max_chars is further split by sentence,
         with a small character overlap between adjacent chunks.
    """
    if is_markdown:
        text = _clean_markdown(text)

    # Split on 2+ blank lines (sections) or single blank line (paragraphs)
    raw_paras = re.split(r"\n{2,}", text)
    raw_paras = [p.strip() for p in raw_paras if p.strip()]

    chunks: List[str] = []
    for para in raw_paras:
        if len(para) <= max_chars:
            chunks.append(para)
        else:
            # Long paragraph → split by sentence with overlap
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) + 1 <= max_chars:
                    buf = (buf + " " + sent).strip()
                else:
                    if buf:
                        chunks.append(buf)
                    # Start next chunk with overlap from end of previous
                    overlap = buf[-overlap_chars:] if len(buf) > overlap_chars else buf
                    buf = (overlap + " " + sent).strip()
            if buf:
                chunks.append(buf)

    return [c for c in chunks if len(c) > 20]   # drop trivially short chunks


def _ingest_file(uploaded_file) -> Tuple[int, int]:
    """
    Parse, chunk, and store one uploaded file.
    Returns (chunks_added, chars_total).
    Silently skips duplicates (same filename already loaded).
    """
    fname = uploaded_file.name
    if fname in st.session_state.uploaded_files:
        return 0, 0

    raw_bytes = uploaded_file.read()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")

    is_md = fname.lower().endswith(".md")
    chunks = _split_into_chunks(text, is_markdown=is_md)
    if not chunks:
        return 0, 0

    engine: RAGSearchEngine = st.session_state.engine
    # Batched addition – one call, single TF‑IDF cache invalidation
    engine.add_batch(chunks)
    # Extend the master chunk list with all new chunks
    st.session_state.chunks.extend(
        (chunk, fname, idx) for idx, chunk in enumerate(chunks)
    )

    st.session_state.uploaded_files.append(fname)
    return len(chunks), len(text)


# ─────────────────────────────────────────────────────────────────────────────
# Render helpers
# ─────────────────────────────────────────────────────────────────────────────
def _hit_card(hit, badge_class: str, badge_label: str) -> None:
    """Render one result card with source attribution."""
    # Look up the source filename for this hit
    if hit.index < len(st.session_state.chunks):
        _, src_file, chunk_idx = st.session_state.chunks[hit.index]
        src_label = f"{src_file} · chunk {chunk_idx + 1}"
    else:
        src_label = "unknown"

    snippet = textwrap.shorten(hit.text, width=300, placeholder=" …")
    snippet_escaped = snippet.replace("<", "&lt;").replace(">", "&gt;")

    st.markdown(f"""
    <div class="hit-card">
      <span class="badge-score {badge_class}">{badge_label} &nbsp;{hit.score:.3f}</span>
      <span class="badge-src">📄 {src_label}</span>
      <div class="hit-text">{snippet_escaped}</div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 RAG Search")
    st.caption("Hybrid TF-IDF + semantic retrieval")
    st.divider()

    # ── File upload ──────────────────────────────────────────────────────────
    st.subheader("📂 Upload documents")
    uploaded = st.file_uploader(
        "Choose .txt or .md files",
        type=["txt", "md"],
        accept_multiple_files=True,
        help="Each file is split into overlapping chunks and embedded automatically.",
    )

    if uploaded:
        new_files = [f for f in uploaded if f.name not in st.session_state.uploaded_files]
        if new_files:
            with st.spinner(f"Ingesting {len(new_files)} file(s)…"):
                for f in new_files:
                    n_chunks, n_chars = _ingest_file(f)
                    if n_chunks:
                        st.success(f"**{f.name}** → {n_chunks} chunks ({n_chars:,} chars)")
                    else:
                        st.info(f"**{f.name}** already loaded or empty — skipped.")

    st.divider()

    # ── Corpus stats ─────────────────────────────────────────────────────────
    n_docs  = len(st.session_state.engine)
    n_files = len(st.session_state.uploaded_files)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{n_files}</div>'
                    f'<div class="stat-label">Files</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{n_docs}</div>'
                    f'<div class="stat-label">Chunks</div></div>', unsafe_allow_html=True)

    if st.session_state.uploaded_files:
        st.divider()
        st.subheader("Loaded files")
        for fname in st.session_state.uploaded_files:
            chunk_count = sum(1 for _, src, _ in st.session_state.chunks if src == fname)
            st.markdown(f"- **{fname}** &nbsp;`{chunk_count} chunks`", unsafe_allow_html=True)

    st.divider()

    # ── Settings ─────────────────────────────────────────────────────────────
    with st.expander("⚙️ Settings"):
        sim_k = st.slider("Similarity results (TF-IDF)", 1, 6, 3)
        sem_k = st.slider("Semantic results (embeddings)", 1, 6, 3)
        st.caption("Changes apply to the next search.")

    # ── Clear corpus ─────────────────────────────────────────────────────────
    st.divider()
    if st.button("🗑️ Clear corpus", use_container_width=True):
        st.session_state.engine.clear()
        st.session_state.chunks.clear()
        st.session_state.uploaded_files.clear()
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Main area
# ─────────────────────────────────────────────────────────────────────────────
st.header("Search your documents")

engine: RAGSearchEngine = st.session_state.engine
engine._sim_k = sim_k
engine._sem_k = sem_k

# ── Empty state ───────────────────────────────────────────────────────────────
if len(engine) == 0:
    st.info(
        "👈 Upload one or more **.txt** or **.md** files from the sidebar to get started.",
        icon="📄",
    )
    st.stop()

# ── Search bar ────────────────────────────────────────────────────────────────
query = st.text_input(
    "Enter your query",
    placeholder="type phrase to search…",
    label_visibility="collapsed",
)

col_search, col_clear = st.columns([5, 1])
with col_search:
    run_search = st.button("🔍 Search", type="primary", use_container_width=True)
with col_clear:
    if st.button("✕ Clear", use_container_width=True):
        st.rerun()

# ── Results ───────────────────────────────────────────────────────────────────
if run_search and query:               # ← only search on explicit button click
    if not query.strip():
        st.warning("Please enter a search query.")
        st.stop()

    with st.spinner("Searching…"):
        results = engine.search(query)

    total = len(results.similarity_hits) + len(results.semantic_hits)
    st.caption(f"**{total} results** for &nbsp;`{query}`", unsafe_allow_html=True)

    col_sim, col_sem = st.columns(2, gap="large")

    with col_sim:
        st.markdown(
            '<div class="section-header header-sim">🔷 Similarity search &nbsp;·&nbsp; TF-IDF cosine</div>',
            unsafe_allow_html=True,
        )
        if results.similarity_hits:
            for hit in results.similarity_hits:
                _hit_card(hit, badge_class="badge-sim", badge_label="SIM")
        else:
            st.info("No similarity matches found.")

    with col_sem:
        st.markdown(
            '<div class="section-header header-sem">🔶 Semantic search &nbsp;·&nbsp; dense embeddings</div>',
            unsafe_allow_html=True,
        )
        if results.semantic_hits:
            for hit in results.semantic_hits:
                _hit_card(hit, badge_class="badge-sem", badge_label="SEM")
        else:
            st.info("No semantic matches found.")

    # ── Full-text expanders ───────────────────────────────────────────────────
    all_hits = results.all_hits()
    if any(len(h.text) > 200 for h in all_hits):
        st.divider()
        st.subheader("Full chunk text")
        for hit in all_hits:
            method_icon = "🔷" if hit.method == "similarity" else "🔶"
            label = f"{method_icon} [{hit.method.upper()} #{hit.rank}]  score={hit.score:.3f}"
            with st.expander(label):
                st.text(hit.text)
                if hit.index < len(st.session_state.chunks):
                    _, src, cidx = st.session_state.chunks[hit.index]
                    st.caption(f"Source: **{src}** · chunk {cidx + 1}")