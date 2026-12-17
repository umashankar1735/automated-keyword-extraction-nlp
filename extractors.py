from __future__ import annotations

import io
import math
import re
from collections import Counter

import networkx as nx
import numpy as np
import yake
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOP_WORDS = {
    "a", "about", "above", "across", "after", "again", "against", "all", "almost", "alone",
    "along", "already", "also", "although", "always", "am", "among", "an", "and", "another",
    "any", "anyone", "anything", "anywhere", "are", "aren", "arent", "around", "as", "at",
    "back", "be", "became", "because", "become", "becomes", "been", "before", "behind",
    "being", "below", "between", "beyond", "both", "but", "by", "can", "cannot", "could",
    "couldn", "couldnt", "did", "didn", "didnt", "do", "does", "doesn", "doesnt", "doing",
    "don", "done", "dont", "down", "during", "each", "either", "else", "enough", "etc",
    "even", "ever", "every", "everyone", "everything", "everywhere", "few", "first", "for",
    "from", "further", "get", "gets", "getting", "give", "given", "go", "goes", "going",
    "got", "had", "has", "have", "having", "he", "hence", "her", "here", "hereafter",
    "hereby", "herein", "hers", "herself", "him", "himself", "his", "how", "however", "i",
    "if", "in", "indeed", "into", "is", "isn", "isnt", "it", "its", "itself", "just",
    "keep", "last", "later", "least", "less", "let", "like", "likely", "made", "mainly",
    "make", "makes", "many", "may", "me", "meanwhile", "might", "more", "moreover", "most",
    "mostly", "much", "must", "my", "myself", "namely", "near", "neither", "never",
    "nevertheless", "new", "next", "no", "nobody", "none", "noone", "nor", "not", "nothing",
    "now", "nowhere", "of", "off", "often", "on", "once", "one", "only", "onto", "or",
    "other", "others", "otherwise", "our", "ours", "ourselves", "out", "over", "own",
    "paper", "per", "perhaps", "present", "proposed", "provide", "provides", "quite",
    "rather", "really", "regarding", "related", "relatively", "respectively", "result",
    "results", "same", "say", "says", "see", "seem", "seemed", "seems", "several", "shall",
    "she", "should", "show", "showed", "shown", "shows", "since", "so", "some", "somehow",
    "someone", "something", "sometimes", "somewhere", "still", "study", "such", "suggest",
    "take", "taken", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "thereafter", "thereby", "therefore", "therein", "thereof", "thereon", "these",
    "they", "this", "those", "though", "three", "through", "throughout", "thru", "thus",
    "to", "together", "too", "toward", "towards", "two", "under", "until", "up", "upon",
    "us", "use", "used", "using", "various", "very", "via", "was", "we", "well", "were",
    "what", "whatever", "when", "where", "whereafter", "whereas", "whereby", "wherein",
    "whereupon", "wherever", "whether", "which", "while", "who", "whoever", "whom",
    "whose", "why", "will", "with", "within", "without", "would", "yet", "you", "your",
    "yours", "yourself", "yourselves",
}

SAMPLE_DOCUMENTS = {
    "NLP & Information Retrieval (Notebook Paper)": (
        "Natural Language Processing and Machine Learning Applications in Information Retrieval.\n\n"
        "Abstract: This research paper investigates the application of advanced natural language processing "
        "techniques and machine learning algorithms in modern information retrieval systems. We explore the "
        "effectiveness of transformer-based models, particularly BERT and its variants, in understanding semantic "
        "relationships within textual data. Our study focuses on keyword extraction, document classification, and "
        "semantic search capabilities. Experimental results demonstrate significant improvements in precision and "
        "recall metrics when compared to traditional bag-of-words approaches. We implemented deep learning "
        "architectures including convolutional neural networks and recurrent neural networks for text analysis. "
        "The research methodology involved comprehensive evaluation on benchmark datasets including Reuters-21578 "
        "and 20 Newsgroups. Statistical significance testing confirmed the superiority of transformer-based "
        "approaches. Feature engineering techniques such as TF-IDF vectorization, Maximal Marginal Relevance, "
        "graph centrality, and n-gram analysis were also investigated. The findings contribute to the advancement "
        "of automated content analysis, scientific indexing, and recommendation systems."
    ),
    "DeepFake Facial Forgery Detection": (
        "Spatio-Temporal Facial Authenticity Verification Using Residual Neural Networks and Frequency Cues.\n\n"
        "The rapid proliferation of generative adversarial networks and diffusion-based face swapping models has "
        "created critical challenges for digital media forensics. In this work, we present a deepfake detection "
        "pipeline combining spatial feature extraction from ResNet-18 backbones with spectral artifact analysis "
        "across video frames. Face bounding boxes are localized with retina face landmarks, aligned cleanly, and "
        "evaluated per frame before temporal confidence aggregation. Experiments on FaceForensics++ and DFDC "
        "benchmarks show that multi-frame ensemble scoring reduces false positives on compressed social media "
        "videos while preserving real-time inference throughput."
    ),
    "Sustainable Precision Agriculture AI": (
        "Multi-Agent Decision Support Systems for Precision Agronomy and Soil Nutrient Optimization.\n\n"
        "Smallholder crop productivity depends heavily on synchronizing fertilization schedules, micro-climate "
        "weather alerts, and mandi price intelligence. This study introduces a modular multi-agent farming "
        "advisor integrating real-time Open-Meteo meteorological APIs, crop-specific NPK dosage scaling, "
        "plant pathology vision diagnostics, and multilingual voice transcription. Field simulations across "
        "paddy, wheat, cotton, and banana cultivation zones indicate improved fertilizer efficiency, lower runoff "
        "loss, and faster disease intervention compared to static seasonal calendars."
    ),
    "Clinical Biomedical Document Mining": (
        "Unsupervised Keyphrase Extraction from Electronic Health Records Using Biomedical Transformers.\n\n"
        "Clinical discharge summaries contain dense medical terminology, diagnostic codes, dosage protocols, "
        "and longitudinal patient risk indicators buried inside unstructured narrative notes. We benchmark "
        "unsupervised statistical extractors, co-occurrence PageRank graphs, and cosine similarity reranking "
        "for clinical concept indexing without labeled training corpora. Combining term frequency heuristics with "
        "maximal marginal relevance yields higher coverage of comorbidity markers and adverse drug reactions."
    ),
}


def extract_text_from_upload(file_bytes: bytes, filename: str) -> tuple[str, str | None]:
    """Extract plain text from uploaded TXT, PDF, or DOCX bytes."""
    lower = (filename or "").lower()
    if lower.endswith(".txt"):
        for enc in ("utf-8", "latin-1"):
            try:
                return file_bytes.decode(enc).strip(), None
            except UnicodeDecodeError:
                continue
        return file_bytes.decode("utf-8", errors="replace").strip(), None

    if lower.endswith(".pdf"):
        reader_cls = None
        try:
            from pypdf import PdfReader
            reader_cls = PdfReader
        except ImportError:
            try:
                from PyPDF2 import PdfReader
                reader_cls = PdfReader
            except ImportError:
                return "", "PDF support requires pypdf or PyPDF2."
        try:
            reader = reader_cls(io.BytesIO(file_bytes))
            pages = [p.extract_text() or "" for p in reader.pages]
            text = "\n".join(pages).strip()
            if not text:
                return "", "No selectable text found inside PDF (it may be a scanned image PDF)."
            return text, None
        except Exception as err:
            return "", f"Could not parse PDF: {err}"

    if lower.endswith(".docx"):
        try:
            from docx import Document

            doc = Document(io.BytesIO(file_bytes))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
            if not text:
                return "", "Uploaded DOCX document contains no readable paragraphs."
            return text, None
        except Exception as err:
            return "", f"Could not parse DOCX: {err}"

    return "", "Unsupported file type. Please upload TXT, PDF, or DOCX."


def _tokenize_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{1,}", (text or "").lower())]


def _split_sentences(text: str) -> list[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip()) if s.strip()]
    return sents if sents else [text.strip()]


def compute_document_stats(text: str) -> dict:
    words = re.findall(r"\b\w+\b", text or "")
    alpha_words = _tokenize_words(text)
    content_words = [w for w in alpha_words if w not in STOP_WORDS]
    sents = _split_sentences(text)
    word_count = len(words)
    unique_count = len(set(alpha_words))
    richness = round((unique_count / len(alpha_words) * 100), 1) if alpha_words else 0.0
    read_min = max(1, math.ceil(word_count / 200)) if word_count else 0
    return {
        "word_count": word_count,
        "sentence_count": len(sents) if word_count else 0,
        "unique_vocab": unique_count,
        "content_tokens": len(content_words),
        "richness_pct": richness,
        "read_minutes": read_min,
        "avg_sentence_len": round(word_count / max(1, len(sents)), 1) if word_count else 0.0,
    }


def _clean_phrase(phrase: str) -> str:
    p = re.sub(r"\s+", " ", (phrase or "").strip().lower())
    p = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", p)
    return p


def _is_valid_phrase(phrase: str) -> bool:
    if not phrase or len(phrase) < 3:
        return False
    tokens = phrase.split()
    if not tokens or all(t in STOP_WORDS or t.isdigit() for t in tokens):
        return False
    if tokens[0] in STOP_WORDS or tokens[-1] in STOP_WORDS:
        return False
    return True


def _normalize_scores(items: list[tuple[str, float]]) -> dict[str, float]:
    if not items:
        return {}
    vals = [s for _, s in items]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {k: 1.0 for k, _ in items}
    return {k: (s - lo) / (hi - lo) for k, s in items}


def extract_tfidf(text: str, top_k: int = 12, ngram_range: tuple[int, int] = (1, 3)) -> list[tuple[str, float]]:
    if not (text or "").strip():
        return []
    docs = [s for s in _split_sentences(text) if len(s.split()) >= 3]
    if len(docs) < 2:
        docs = [text]

    vec = TfidfVectorizer(
        ngram_range=ngram_range,
        stop_words="english",
        max_features=1200,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9-]{2,}\b",
    )
    try:
        mat = vec.fit_transform(docs)
    except ValueError:
        return []

    features = vec.get_feature_names_out()
    # Combine mean salience across sentences + full-text TF weight
    scores = np.asarray(mat.mean(axis=0)).ravel()
    pairs = []
    for term, score in zip(features, scores):
        cleaned = _clean_phrase(term)
        if score > 0 and _is_valid_phrase(cleaned):
            pairs.append((cleaned, float(score)))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_k]


def extract_rake(text: str, top_k: int = 12, max_words: int = 4) -> list[tuple[str, float]]:
    """Pure-Python RAKE (Rose et al., 2010) — zero runtime NLTK corpus downloads."""
    if not (text or "").strip():
        return []
    sentences = re.split(r"[.!?,;:\n()\[\]\"']+", text.lower())
    candidates = []
    for chunk in sentences:
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9-]*", chunk)
        cur = []
        for tok in tokens:
            if tok in STOP_WORDS or len(tok) < 2 or tok.isdigit():
                if cur:
                    if 1 <= len(cur) <= max_words:
                        candidates.append(cur)
                    cur = []
            else:
                cur.append(tok)
        if cur and 1 <= len(cur) <= max_words:
            candidates.append(cur)

    if not candidates:
        return []

    word_freq = Counter()
    word_deg = Counter()
    for phrase in candidates:
        deg = len(phrase)
        for w in phrase:
            word_freq[w] += 1
            word_deg[w] += deg

    word_score = {w: word_deg[w] / word_freq[w] for w in word_freq}
    phrase_scores = {}
    for phrase in candidates:
        key = _clean_phrase(" ".join(phrase))
        if _is_valid_phrase(key):
            score = sum(word_score[w] for w in phrase)
            if key not in phrase_scores or score > phrase_scores[key]:
                phrase_scores[key] = float(score)

    ranked = sorted(phrase_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def extract_yake(text: str, top_k: int = 12, max_ngram: int = 3) -> list[tuple[str, float]]:
    if not (text or "").strip():
        return []
    kw_ext = yake.KeywordExtractor(
        lan="en",
        n=max_ngram,
        dedupLim=0.85,
        dedupFunc="seqm",
        windowsSize=2,
        top=top_k * 2,
    )
    raw = kw_ext.extract_keywords(text)
    cleaned_map = {}
    for phrase, yake_score in raw:
        key = _clean_phrase(phrase)
        if _is_valid_phrase(key):
            # Convert YAKE score (smaller = better) into positive salience (0, 1]
            salience = 1.0 / (1.0 + max(0.0, float(yake_score)))
            if key not in cleaned_map or salience > cleaned_map[key]:
                cleaned_map[key] = salience
    ranked = sorted(cleaned_map.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def build_cooccurrence_graph(text: str, window_size: int = 4, min_freq: int = 1) -> tuple[nx.Graph, dict[str, float]]:
    tokens = [w for w in _tokenize_words(text) if w not in STOP_WORDS and len(w) > 2]
    freq = Counter(tokens)
    valid = {w for w, c in freq.items() if c >= min_freq}
    graph = nx.Graph()
    for w in valid:
        graph.add_node(w, freq=freq[w])

    for i in range(len(tokens)):
        w1 = tokens[i]
        if w1 not in valid:
            continue
        for j in range(i + 1, min(i + window_size, len(tokens))):
            w2 = tokens[j]
            if w2 in valid and w1 != w2:
                if graph.has_edge(w1, w2):
                    graph[w1][w2]["weight"] += 1
                else:
                    graph.add_edge(w1, w2, weight=1)

    # Prune isolated nodes if graph already has connected terms
    connected = [n for n, d in graph.degree() if d > 0]
    if len(connected) >= 3:
        graph = graph.subgraph(connected).copy()

    if graph.number_of_nodes() == 0:
        return graph, {}
    try:
        pagerank = nx.pagerank(graph, weight="weight")
    except Exception:
        pagerank = nx.degree_centrality(graph)
    return graph, pagerank


def extract_textrank_graph(
    text: str,
    top_k: int = 12,
    window_size: int = 4,
    ngram_range: tuple[int, int] = (1, 3),
) -> tuple[list[tuple[str, float]], nx.Graph, dict[str, float]]:
    graph, pagerank = build_cooccurrence_graph(text, window_size=window_size, min_freq=1)
    if not pagerank:
        return [], graph, {}

    # Score candidate n-grams using average + summed PageRank centrality of member words
    tokens = _tokenize_words(text)
    max_n = max(1, ngram_range[1])
    min_n = max(1, ngram_range[0])
    phrase_scores = {}

    for n in range(min_n, max_n + 1):
        for i in range(len(tokens) - n + 1):
            span = tokens[i : i + n]
            if span[0] in STOP_WORDS or span[-1] in STOP_WORDS:
                continue
            content = [t for t in span if t not in STOP_WORDS]
            if not content or any(len(t) < 3 for t in content):
                continue
            phrase = _clean_phrase(" ".join(span))
            if _is_valid_phrase(phrase):
                node_scores = [pagerank.get(t, 0.0) for t in content]
                if any(s > 0 for s in node_scores):
                    # Combine sum and mean to balance crisp multi-word phrases and central terms
                    score = sum(node_scores) * (1.0 + 0.15 * (len(set(content)) - 1)) / (1.0 + 0.25 * (n - 1))
                    if phrase not in phrase_scores or score > phrase_scores[phrase]:
                        phrase_scores[phrase] = float(score)

    ranked = sorted(phrase_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k], graph, pagerank


def extract_mmr_semantic(
    text: str,
    top_k: int = 12,
    ngram_range: tuple[int, int] = (1, 3),
    diversity: float = 0.5,
) -> list[tuple[str, float]]:
    """
    Lightweight Semantic + Maximal Marginal Relevance (MMR) extractor.
    Ranks candidate n-grams via character+word cosine similarity to the document
    and applies MMR reranking controlled by `diversity` in [0, 1].
    """
    if not (text or "").strip():
        return []
    count_vec = CountVectorizer(
        ngram_range=ngram_range,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9-]{2,}\b",
        max_features=300,
    )
    try:
        count_vec.fit([text])
    except ValueError:
        return []

    raw_cands = [c for c in count_vec.get_feature_names_out() if _is_valid_phrase(_clean_phrase(c))]
    candidates = list(dict.fromkeys(_clean_phrase(c) for c in raw_cands))
    if not candidates:
        return []

    embedder = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    corpus = [text.lower()] + candidates
    matrix = embedder.fit_transform(corpus)
    doc_vec = matrix[0:1]
    cand_vecs = matrix[1:]

    doc_sims = cosine_similarity(cand_vecs, doc_vec).ravel()
    cand_sims = cosine_similarity(cand_vecs)

    # Boost slight preference for natural term frequency within the document
    freq_bonus = np.array([min(0.12, 0.03 * text.lower().count(c)) for c in candidates])
    relevance = doc_sims + freq_bonus

    selected_idx = [int(np.argmax(relevance))]
    remaining = [i for i in range(len(candidates)) if i != selected_idx[0]]
    lam = max(0.05, min(1.0, 1.0 - float(diversity)))

    target_k = min(top_k, len(candidates))
    while len(selected_idx) < target_k and remaining:
        mmr_scores = []
        for idx in remaining:
            rel_score = relevance[idx]
            max_sim_to_sel = max(cand_sims[idx, sel] for sel in selected_idx)
            mmr = lam * rel_score - (1.0 - lam) * max_sim_to_sel
            mmr_scores.append((mmr, idx))
        best_idx = max(mmr_scores, key=lambda x: x[0])[1]
        selected_idx.append(best_idx)
        remaining.remove(best_idx)

    return [(candidates[i], float(max(0.0, relevance[i]))) for i in selected_idx]


def extract_hybrid(
    text: str,
    top_k: int = 12,
    ngram_range: tuple[int, int] = (1, 3),
    diversity: float = 0.5,
    window_size: int = 4,
    weights: dict[str, float] | None = None,
) -> tuple[list[dict], nx.Graph, dict[str, float], dict[str, list[tuple[str, float]]]]:
    w = weights or {
        "tfidf": 0.25,
        "rake": 0.20,
        "yake": 0.20,
        "textrank": 0.15,
        "mmr": 0.20,
    }
    pool_k = max(top_k * 2, 20)
    tfidf_res = extract_tfidf(text, top_k=pool_k, ngram_range=ngram_range)
    rake_res = extract_rake(text, top_k=pool_k, max_words=max(2, ngram_range[1]))
    yake_res = extract_yake(text, top_k=pool_k, max_ngram=max(1, ngram_range[1]))
    textrank_res, graph, pagerank = extract_textrank_graph(
        text, top_k=pool_k, window_size=window_size, ngram_range=ngram_range
    )
    mmr_res = extract_mmr_semantic(text, top_k=pool_k, ngram_range=ngram_range, diversity=diversity)

    norm_maps = {
        "tfidf": _normalize_scores(tfidf_res),
        "rake": _normalize_scores(rake_res),
        "yake": _normalize_scores(yake_res),
        "textrank": _normalize_scores(textrank_res),
        "mmr": _normalize_scores(mmr_res),
    }

    total_w = sum(w.values())
    if total_w <= 0:
        w = {k: 0.2 for k in ("tfidf", "rake", "yake", "textrank", "mmr")}
        total_w = 1.0
    all_terms = set().union(*[m.keys() for m in norm_maps.values()])
    fused = []
    lower_text = (text or "").lower()
    for term in all_terms:
        s_tfidf = norm_maps["tfidf"].get(term, 0.0)
        s_rake = norm_maps["rake"].get(term, 0.0)
        s_yake = norm_maps["yake"].get(term, 0.0)
        s_tr = norm_maps["textrank"].get(term, 0.0)
        s_mmr = norm_maps["mmr"].get(term, 0.0)
        score = (
            w["tfidf"] * s_tfidf
            + w["rake"] * s_rake
            + w["yake"] * s_yake
            + w["textrank"] * s_tr
            + w["mmr"] * s_mmr
        ) / total_w
        methods_hit = sum(1 for val in (s_tfidf, s_rake, s_yake, s_tr, s_mmr) if val > 0)
        occ = len(re.findall(rf"\b{re.escape(term)}\b", lower_text))
        fused.append({
            "Keyword": term,
            "Hybrid Score": round(score, 4),
            "TF-IDF": round(s_tfidf, 3),
            "RAKE": round(s_rake, 3),
            "YAKE!": round(s_yake, 3),
            "TextRank": round(s_tr, 3),
            "MMR Semantic": round(s_mmr, 3),
            "Methods Agreed": methods_hit,
            "Occurrences": occ,
        })

    fused.sort(key=lambda r: (r["Hybrid Score"], r["Methods Agreed"], r["Occurrences"]), reverse=True)
    per_method = {
        "TF-IDF": tfidf_res[:top_k],
        "RAKE": rake_res[:top_k],
        "YAKE!": yake_res[:top_k],
        "TextRank (Graph)": textrank_res[:top_k],
        "MMR Semantic": mmr_res[:top_k],
    }
    return fused[:top_k], graph, pagerank, per_method


def evaluate_diversity(phrases: list[str]) -> dict:
    if not phrases:
        return {"diversity_pct": 0.0, "unique_words": 0, "avg_words": 0.0}
    words = [w for p in phrases for w in p.split()]
    unique_w = len(set(words))
    div_pct = round((unique_w / len(words) * 100), 1) if words else 0.0
    avg_len = round(len(words) / len(phrases), 2)
    return {
        "diversity_pct": div_pct,
        "unique_words": unique_w,
        "avg_words": avg_len,
    }
