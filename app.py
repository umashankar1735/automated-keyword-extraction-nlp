import html
import re
import time

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from extractors import (
    SAMPLE_DOCUMENTS,
    compute_document_stats,
    evaluate_diversity,
    extract_hybrid,
    extract_text_from_upload,
)

st.set_page_config(
    page_title="KeyMiner NLP — Automated Keyword Extraction",
    page_icon="🔍",
    layout="wide",
)

_e = html.escape

METHODS = [
    "Hybrid Ensemble (All 5 Methods)",
    "MMR Semantic Diversity",
    "TF-IDF (Sentence Salience)",
    "YAKE! (Statistical Unsupervised)",
    "RAKE (Phrase Co-occurrence)",
    "TextRank (Graph PageRank)",
]

NGRAM_MAP = {
    "1 (Unigrams only)": (1, 1),
    "1–2 (Words & Bigrams)": (1, 2),
    "1–3 (Rich Technical Phrases)": (1, 3),
}

PILL_COLORS = [
    ("#2563eb", "rgba(37, 99, 235, 0.14)", "rgba(37, 99, 235, 0.36)"),
    ("#059669", "rgba(5, 150, 105, 0.14)", "rgba(5, 150, 105, 0.36)"),
    ("#7c3aed", "rgba(124, 58, 237, 0.14)", "rgba(124, 58, 237, 0.36)"),
    ("#d97706", "rgba(217, 119, 6, 0.14)", "rgba(217, 119, 6, 0.36)"),
    ("#0d9488", "rgba(13, 148, 136, 0.14)", "rgba(13, 148, 136, 0.36)"),
]


def _card_container():
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def _safe_dataframe(df):
    try:
        st.dataframe(df, use_container_width=True, hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True)


def _inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        .block-container {
            padding-top: 3.75rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1280px !important;
        }
        button[kind="primary"], [data-testid="baseButton-primary"] {
            background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
            border: 1px solid #2563eb !important;
            color: #ffffff !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 16px !important;
            border-color: rgba(148, 163, 184, 0.24) !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
        }
        .kw-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
            padding: 15px 20px;
            margin-top: 4px;
            margin-bottom: 14px;
            border-radius: 16px;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.08) 0%, rgba(15, 23, 42, 0.02) 100%);
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        }
        .kw-brand { display: flex; align-items: center; gap: 12px; }
        .kw-logo {
            width: 44px; height: 44px; border-radius: 12px;
            background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
            color: #ffffff; display: flex; align-items: center; justify-content: center;
            font-size: 21px; flex-shrink: 0;
            box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25);
        }
        .kw-title-row { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }
        .kw-title {
            font-size: 1.32rem; font-weight: 800; letter-spacing: -0.02em;
            margin: 0 !important; padding: 0 !important; line-height: 1.15 !important;
        }
        .kw-badge {
            display: inline-flex; align-items: center; padding: 2px 9px; border-radius: 999px;
            font-size: 11px; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
            background: rgba(37, 99, 235, 0.14); color: #2563eb; border: 1px solid rgba(37, 99, 235, 0.32);
        }
        .kw-subtitle { font-size: 0.82rem; opacity: 0.78; margin: 4px 0 0 0 !important; }
        .kw-pills { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
        .kw-pill {
            display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px;
            border-radius: 10px; font-size: 12px; font-weight: 600;
            border: 1px solid rgba(148, 163, 184, 0.26); background: rgba(148, 163, 184, 0.08);
            white-space: nowrap;
        }
        .kw-kpi-grid {
            display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px; margin-bottom: 16px; align-items: stretch;
        }
        .kw-kpi-card {
            border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 16px; padding: 14px 16px;
            background: rgba(148, 163, 184, 0.04); box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
            display: flex; flex-direction: column; justify-content: space-between; min-height: 116px;
        }
        .acc-blue { border-top: 4px solid #2563eb; }
        .acc-green { border-top: 4px solid #059669; }
        .acc-amber { border-top: 4px solid #d97706; }
        .acc-violet { border-top: 4px solid #7c3aed; }
        .kw-kpi-label {
            font-size: 11px; font-weight: 700; letter-spacing: 0.06em;
            text-transform: uppercase; opacity: 0.72; margin-bottom: 6px;
        }
        .kw-kpi-val {
            font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;
            font-size: 1.22rem; font-weight: 700; line-height: 1.25; margin-bottom: 10px;
            word-break: break-word;
        }
        .kw-kpi-sub {
            border: 1px solid rgba(148, 163, 184, 0.2); background: rgba(148, 163, 184, 0.07);
            border-radius: 9px; padding: 6px 9px; font-size: 11.5px; font-weight: 600;
            opacity: 0.88; margin-top: auto;
        }
        .kw-chip-wrap { display: flex; flex-wrap: wrap; gap: 9px; margin: 8px 0 14px 0; }
        .kw-chip {
            display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px;
            border-radius: 999px; font-size: 13px; font-weight: 700;
        }
        .kw-chip-score {
            font-family: 'JetBrains Mono', monospace; font-size: 11px; opacity: 0.85;
            padding: 1px 6px; border-radius: 999px; background: rgba(148, 163, 184, 0.18);
        }
        .kw-highlight-box {
            border: 1px solid rgba(148, 163, 184, 0.24); border-radius: 14px;
            padding: 14px 16px; line-height: 1.7; font-size: 0.92rem;
            background: rgba(148, 163, 184, 0.03);
        }
        .kw-mark {
            background: rgba(37, 99, 235, 0.16); border-bottom: 2px solid #2563eb;
            padding: 1px 4px; border-radius: 5px; font-weight: 700;
        }
        @media (max-width: 1024px) {
            .kw-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 640px) {
            .kw-kpi-grid { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header(method_label, top_k, ngram_label, diversity):
    short_method = method_label.split(" (")[0]
    st.markdown(
        (
            '<div class="kw-header">'
            '<div class="kw-brand">'
            '<div class="kw-logo">🔍</div>'
            '<div>'
            '<div class="kw-title-row">'
            '<div class="kw-title">Automated Keyword Extraction</div>'
            '<span class="kw-badge">Unsupervised NLP</span>'
            '</div>'
            '<p class="kw-subtitle">Multi-method scientific keyphrase mining · TF-IDF, RAKE, YAKE!, TextRank &amp; MMR Diversity</p>'
            '</div>'
            '</div>'
            '<div class="kw-pills">'
            f'<span class="kw-pill">⚙️ {_e(short_method)}</span>'
            f'<span class="kw-pill">🏷️ Top {top_k}</span>'
            f'<span class="kw-pill">🔤 {_e(ngram_label.split(" ")[0])}</span>'
            f'<span class="kw-pill">🎛️ MMR λ={1.0 - diversity:.2f}</span>'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _render_kpis(stats, top_kw, div_stats, elapsed_ms):
    st.markdown(
        (
            '<div class="kw-kpi-grid">'
            '<div class="kw-kpi-card acc-blue">'
            '<div class="kw-kpi-label">📄 Document Volume</div>'
            f'<div class="kw-kpi-val">{stats["word_count"]} words</div>'
            f'<div class="kw-kpi-sub">{stats["sentence_count"]} sentences · ~{stats["read_minutes"]} min read</div>'
            '</div>'
            '<div class="kw-kpi-card acc-green">'
            '<div class="kw-kpi-label">📚 Vocabulary Richness</div>'
            f'<div class="kw-kpi-val">{stats["richness_pct"]}%</div>'
            f'<div class="kw-kpi-sub">{stats["unique_vocab"]} unique terms · Avg {stats["avg_sentence_len"]} words/sent</div>'
            '</div>'
            '<div class="kw-kpi-card acc-amber">'
            '<div class="kw-kpi-label">🏆 Top Extracted Term</div>'
            f'<div class="kw-kpi-val">{_e(top_kw or "—")}</div>'
            f'<div class="kw-kpi-sub">Extracted in {elapsed_ms:.0f} ms</div>'
            '</div>'
            '<div class="kw-kpi-card acc-violet">'
            '<div class="kw-kpi-label">🎯 Keyphrase Diversity</div>'
            f'<div class="kw-kpi-val">{div_stats["diversity_pct"]}%</div>'
            f'<div class="kw-kpi-sub">{div_stats["unique_words"]} unique tokens · Avg {div_stats["avg_words"]} words/phrase</div>'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _render_chips(items):
    chips = []
    for idx, (kw, score) in enumerate(items):
        fg, bg, brd = PILL_COLORS[idx % len(PILL_COLORS)]
        chips.append(
            f'<span class="kw-chip" style="color:{fg};background:{bg};border:1px solid {brd};">'
            f'#{idx + 1} {_e(kw)}<span class="kw-chip-score">{score:.3f}</span></span>'
        )
    st.markdown(f'<div class="kw-chip-wrap">{"".join(chips)}</div>', unsafe_allow_html=True)


def _render_highlighted_text(text, phrases, max_chars=4000):
    truncated = len(text) > max_chars
    preview = text[:max_chars] if truncated else text
    escaped = _e(preview)
    if phrases:
        sorted_p = sorted({p for p in phrases if len(p) >= 3}, key=len, reverse=True)
        pattern = re.compile(r"\b(" + "|".join(re.escape(_e(p)) for p in sorted_p) + r")\b", re.IGNORECASE)
        escaped = pattern.sub(lambda m: f'<span class="kw-mark">{m.group(0)}</span>', escaped)
    escaped = escaped.replace("\n", "<br/>")
    if truncated:
        escaped += '<br/><br/><em>… Showing highlighted preview of first 4,000 characters (full document analyzed).</em>'
    st.markdown(f'<div class="kw-highlight-box">{escaped}</div>', unsafe_allow_html=True)


def _plot_network(graph, pagerank, max_nodes=28):
    if graph.number_of_nodes() == 0:
        return None
    top_nodes = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)[:max_nodes]
    keep = {n for n, _ in top_nodes}
    sub = graph.subgraph(keep).copy()
    if sub.number_of_nodes() == 0:
        return None

    pos = nx.spring_layout(sub, seed=42, k=0.75)
    edge_x, edge_y = [], []
    for u, v in sub.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.1, color="rgba(148, 163, 184, 0.45)"),
        hoverinfo="none",
        mode="lines",
    )

    node_x, node_y, node_text, node_size, node_color = [], [], [], [], []
    for n in sub.nodes():
        x, y = pos[n]
        pr = pagerank.get(n, 0.01)
        freq = sub.nodes[n].get("freq", 1)
        deg = sub.degree(n)
        node_x.append(x)
        node_y.append(y)
        node_size.append(16 + min(34, pr * 600))
        node_color.append(pr)
        node_text.append(f"<b>{n}</b><br>PageRank: {pr:.4f}<br>Frequency: {freq} | Degree: {deg}")

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=list(sub.nodes()),
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        textfont=dict(size=11),
        marker=dict(
            showscale=True,
            colorscale="Blues",
            color=node_color,
            size=node_size,
            colorbar=dict(title="PageRank", thickness=12),
            line=dict(width=1.5, color="#ffffff"),
        ),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False,
        hovermode="closest",
        margin=dict(l=10, r=10, t=20, b=10),
        height=470,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


_inject_styles()

with st.sidebar:
    st.header("🎛️ Extraction Controls")
    method_choice = st.selectbox("Extraction Algorithm", METHODS, index=0)
    top_k = st.slider("Top-K Keywords", min_value=5, max_value=25, value=12, step=1)
    ngram_choice = st.selectbox("N-Gram Phrase Span", list(NGRAM_MAP.keys()), index=2)
    ngram_range = NGRAM_MAP[ngram_choice]
    diversity = st.slider(
        "MMR Diversity (0 = Relevance · 1 = Max Diversity)",
        min_value=0.0,
        max_value=1.0,
        value=0.50,
        step=0.05,
    )
    window_size = st.slider("Graph Co-occurrence Window", min_value=2, max_value=8, value=4, step=1)

    with st.expander("⚖️ Hybrid Ensemble Weights", expanded=False):
        w_tfidf = st.slider("TF-IDF", 0.0, 1.0, 0.25, 0.05)
        w_rake = st.slider("RAKE", 0.0, 1.0, 0.20, 0.05)
        w_yake = st.slider("YAKE!", 0.0, 1.0, 0.20, 0.05)
        w_tr = st.slider("TextRank", 0.0, 1.0, 0.15, 0.05)
        w_mmr = st.slider("MMR Semantic", 0.0, 1.0, 0.20, 0.05)
        weights = {
            "tfidf": w_tfidf,
            "rake": w_rake,
            "yake": w_yake,
            "textrank": w_tr,
            "mmr": w_mmr,
        }
        if sum(weights.values()) <= 0:
            st.caption("All weights set to 0 — defaulting to equal weights (0.20 each).")

_render_header(method_choice, top_k, ngram_choice, diversity)

with _card_container():
    input_mode = st.radio(
        "Document Source",
        ["📚 Sample Research Paper", "✍️ Paste Custom Text", "📎 Upload PDF / DOCX / TXT"],
        horizontal=True,
    )

    active_text = ""
    if input_mode == "📚 Sample Research Paper":
        sample_name = st.selectbox("Select Benchmark Paper Abstract", list(SAMPLE_DOCUMENTS.keys()), index=0)
        active_text = st.text_area(
            "Paper Text (Editable)",
            value=SAMPLE_DOCUMENTS[sample_name],
            height=175,
        )
    elif input_mode == "✍️ Paste Custom Text":
        active_text = st.text_area(
            "Paste Research Abstract, Article, or Manuscript",
            value="",
            height=190,
            placeholder="Paste at least 2-3 sentences of scientific or technical text here...",
        )
    else:
        up_file = st.file_uploader("Upload Research Manuscript", type=["pdf", "docx", "txt"])
        if up_file is not None:
            parsed_text, parse_err = extract_text_from_upload(up_file.getvalue(), up_file.name)
            if parse_err:
                st.error(parse_err)
            else:
                st.success(f"Loaded `{up_file.name}` cleanly ({len(parsed_text.split())} words).")
                active_text = st.text_area("Extracted Text Preview", value=parsed_text, height=175)

if not active_text.strip():
    st.info("Select a sample paper, paste text, or upload a PDF/DOCX/TXT document above to extract keywords.")
    st.stop()

t0 = time.perf_counter()
stats = compute_document_stats(active_text)
fused_rows, graph, pagerank, per_method = extract_hybrid(
    active_text,
    top_k=top_k,
    ngram_range=ngram_range,
    diversity=diversity,
    window_size=window_size,
    weights=weights,
)

if method_choice.startswith("Hybrid"):
    primary_pairs = [(r["Keyword"], r["Hybrid Score"]) for r in fused_rows]
elif method_choice.startswith("MMR"):
    primary_pairs = per_method.get("MMR Semantic", [])
elif method_choice.startswith("TF-IDF"):
    primary_pairs = per_method.get("TF-IDF", [])
elif method_choice.startswith("YAKE"):
    primary_pairs = per_method.get("YAKE!", [])
elif method_choice.startswith("RAKE"):
    primary_pairs = per_method.get("RAKE", [])
else:
    primary_pairs = per_method.get("TextRank (Graph)", [])

elapsed_ms = (time.perf_counter() - t0) * 1000.0
div_stats = evaluate_diversity([k for k, _ in primary_pairs])
top_kw = primary_pairs[0][0] if primary_pairs else "—"

_render_kpis(stats, top_kw, div_stats, elapsed_ms)

tab1, tab2, tab3, tab4 = st.tabs([
    "🏷️ Keywords & Highlighted Text",
    "📊 Salience Chart",
    "🕸️ Co-occurrence Network",
    "⚖️ Method Comparison",
])

with tab1:
    st.markdown("**Extracted Keyphrases (Ranked by Salience)**")
    if primary_pairs:
        _render_chips(primary_pairs)
    else:
        st.info("No valid technical keywords detected — try adding a longer scientific paragraph or widening the N-gram span.")

    c_left, c_right = st.columns([1.35, 1], gap="medium")
    with c_left:
        st.markdown("**Inline Highlighted Document Preview**")
        _render_highlighted_text(active_text, [k for k, _ in primary_pairs])
    with c_right:
        st.markdown("**Ranked Export Table**")
        if primary_pairs:
            if method_choice.startswith("Hybrid") and fused_rows:
                out_df = pd.DataFrame(fused_rows)
            else:
                out_df = pd.DataFrame([{"Rank": i + 1, "Keyword": k, "Score": round(s, 4)} for i, (k, s) in enumerate(primary_pairs)])
            _safe_dataframe(out_df)

            csv_data = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Keywords CSV",
                data=csv_data,
                file_name="extracted_keywords.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.caption("Comma-separated Index Keywords:")
            st.code(", ".join(k for k, _ in primary_pairs), language=None)
        else:
            st.caption("No keywords available to export.")

with tab2:
    if primary_pairs:
        chart_df = pd.DataFrame(primary_pairs[::-1], columns=["Keyword", "Score"])
        max_x = max(float(chart_df["Score"].max()), 0.01)
        fig = go.Figure(
            go.Bar(
                x=chart_df["Score"],
                y=chart_df["Keyword"],
                orientation="h",
                marker=dict(color=chart_df["Score"], colorscale="Blues"),
                text=[f"{v:.3f}" for v in chart_df["Score"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_layout(
            title=f"Top {len(primary_pairs)} Keywords — {method_choice.split(' (')[0]}",
            height=max(360, 28 * len(primary_pairs)),
            margin=dict(l=10, r=55, t=45, b=20),
            xaxis=dict(title="Normalized / Algorithm Score", range=[0, max_x * 1.18]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No keywords extracted yet to chart.")

with tab3:
    st.caption(
        f"Word Co-occurrence Graph (window = {window_size} tokens) · Node size & shading represent PageRank centrality across {graph.number_of_nodes()} connected terms."
    )
    net_fig = _plot_network(graph, pagerank)
    if net_fig is not None:
        st.plotly_chart(net_fig, use_container_width=True)
    else:
        st.info("Provide a slightly longer paragraph so co-occurrence edges can form between terms.")

with tab4:
    st.caption("Side-by-side comparison across all 5 unsupervised algorithms + Hybrid Ensemble on your active document.")
    comp_rows = []
    all_sets = [("Hybrid", [(r["Keyword"], r["Hybrid Score"]) for r in fused_rows])] + list(per_method.items())
    for m_name, m_items in all_sets:
        m_div = evaluate_diversity([k for k, _ in m_items])
        comp_rows.append({
            "Method": m_name,
            "Top Keyword": m_items[0][0] if m_items else "—",
            "Diversity %": m_div["diversity_pct"],
            "Avg Phrase Words": m_div["avg_words"],
            "Top 5 Terms": ", ".join(k for k, _ in m_items[:5]),
        })
    _safe_dataframe(pd.DataFrame(comp_rows))
