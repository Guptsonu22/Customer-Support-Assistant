"""Hybrid semantic + lexical retriever with canonical deduplication and relevance gating."""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from app.services.embeddings import EmbeddingService
from app.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.+/-][a-z0-9]+)*%?")

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "finbase", "for", "from", "get", "have", "how", "i", "if", "in", "is",
    "it", "me", "my", "of", "on", "or", "per", "please", "should", "tell",
    "that", "the", "their", "them", "there", "these", "they", "this", "to",
    "us", "was", "what", "when", "where", "which", "who", "will", "with",
    "would", "you", "your",
}

_CONTENT_TYPE_PRIORITY: Dict[str, int] = {
    "structured_table": 2,
    "policy_section": 1,
    "faq": 0,
}

_QUERY_ABBREV_EXPANSIONS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bfd\b", re.IGNORECASE), "FD Fixed Deposit"),
    (re.compile(r"\bovd\b", re.IGNORECASE), "OVD Officially Valid Documents"),
    (re.compile(r"\bmad\b", re.IGNORECASE), "MAD Minimum Amount Due"),
    (re.compile(r"\btat\b", re.IGNORECASE), "TAT turnaround time"),
    (re.compile(r"\b(?:stolen|lost|misplaced)\b", re.IGNORECASE), "stolen lost freeze block emergency protection"),
    (
        re.compile(r"\bstop\b(?=.*\b(?:card|cards|payment|payments|fraud|transaction|transactions)\b)|\b(?:card|cards)\b(?=.*\b(?:stop|freeze|block|lost|stolen)\b)", re.IGNORECASE),
        "freeze block emergency protection",
    ),
    (re.compile(r"\blakhs?\b", re.IGNORECASE), "lakh 1,00,000"),
    (re.compile(r"\bbreak(?:ing)?\b(?=.*\b(?:fd|deposit|fixed)\b)", re.IGNORECASE), "break premature liquidation"),
    (re.compile(r"\bpremature\s+withdrawal\b", re.IGNORECASE), "premature liquidation penalty"),
    (
        re.compile(
            r"\b(?:cash\s+back|money\s+back|refund(?:ed)?|get\s+(?:my|the)?\s*(?:cash|money)\s+back)\b"
            r"(?=.*\b(?:upi|payment|transfer|transaction|debit(?:ed)?|fail(?:ed|s|ure)?)\b)",
            re.IGNORECASE,
        ),
        "reversal reversed auto-reversal turnaround time tat",
    ),
)

# Explicit product-specifier pattern: e.g. "home loan", "car loans", "health insurance"
# Used ONLY to verify whether the requested product phrase actually exists in retrieved chunks.
_PRODUCT_SPECIFIER_RE = re.compile(
    r"\b([a-z]+)\s+(loans?|insurances?|mortgages?|policies?|stock\s+prices?|share\s+prices?)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_COMPOUND_PRODUCTS_RE = re.compile(
    r"\b("
    r"mortgage\s+services?|home\s+mortgages?|"
    r"stock\s+trading(?:\s+platforms?)?|trading\s+platforms?|"
    r"equity\s+trading|share\s+trading|forex\s+trading|"
    r"demat\s+accounts?|stock\s+brokerages?|brokerage\s+accounts?|"
    r"gold\s+loans?|education\s+loans?|business\s+loans?"
    r")\b",
    re.IGNORECASE,
)
_GENERIC_MODIFIERS: Set[str] = {
    "a", "an", "the", "any", "this", "that", "your", "my", "finbase", "new",
    "get", "offer", "provide", "have", "take", "apply", "for", "on", "in",
    "current", "applicable", "standard", "maximum", "minimum", "monthly",
    "annual", "quick", "instant", "urgent", "fast", "easy", "short", "long",
    "small", "large", "retail", "unsecured", "digital", "online", "active",
    "existing", "eligible", "total", "full", "all", "such", "other", "same",
}


@dataclass
class RetrievedChunk:
    """Single retrieved knowledge chunk with calibrated similarity and lexical diagnostics."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any]
    semantic_score: float
    lexical_score: float
    relevance_score: float


@dataclass
class RetrievalResult:
    """Full output of the retrieval stage including relevance gate decision."""

    query: str
    chunks: List[RetrievedChunk] = field(default_factory=list)
    sufficient_context: bool = False
    top_semantic_score: float = 0.0
    top_relevance_score: float = 0.0
    chunks_considered: int = 0
    retrieval_latency_ms: float = 0.0
    abstention_reason: Optional[str] = None


def _tokenize(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) >= 2]


def _expand_query_abbreviations(query: str) -> str:
    expanded = query
    for pattern, replacement in _QUERY_ABBREV_EXPANSIONS:
        if pattern.search(expanded):
            extra_tokens = [tok for tok in replacement.split() if tok.lower() not in expanded.lower()]
            if extra_tokens:
                expanded = f"{expanded} {' '.join(extra_tokens)}"
    return expanded


def _compute_bm25_score(
    query_tokens: List[str],
    doc_tf: Counter[str],
    doc_len: int,
    avg_dl: float,
    idf_map: Dict[str, float],
    doc_lower: str,
    k1: float = 1.4,
    b: float = 0.75,
    synonym_tokens: Optional[List[str]] = None,
) -> float:
    """Compute Okapi BM25 score normalized smoothly into [0, 1] for hybrid relevance fusion."""
    if (not query_tokens and not synonym_tokens) or not doc_lower or doc_len <= 0:
        return 0.0

    unique_core = list(dict.fromkeys(query_tokens))
    core_set = set(unique_core)
    unique_syn = [tok for tok in dict.fromkeys(synonym_tokens or []) if tok not in core_set]
    raw_bm25 = 0.0
    max_possible = 0.0
    safe_avg_dl = max(avg_dl, 1.0)
    ideal_denom = 2.0 + k1

    def _term_tf(tok: str) -> int:
        tf = doc_tf.get(tok, 0)
        if tf == 0 and len(tok) >= 4 and tok in doc_lower:
            tf = 1  # Substring compound match fallback (e.g. '15g/15h', hyphenated codes)
        return tf

    for tok in unique_core:
        weight = 1.45 if any(ch.isdigit() for ch in tok) or "-" in tok else 1.0
        idf = idf_map.get(tok, 1.0) * weight
        tf = _term_tf(tok)
        if tf > 0:
            denom = tf + k1 * (1.0 - b + b * (doc_len / safe_avg_dl))
            raw_bm25 += idf * ((tf * (k1 + 1.0)) / denom)
        max_possible += idf * ((2.0 * (k1 + 1.0)) / ideal_denom)

    # Treat matched query synonyms as disjunctive evidence without inflating denominator for unmatched alternatives
    for tok in unique_syn:
        tf = _term_tf(tok)
        if tf > 0:
            idf = idf_map.get(tok, 1.0) * 0.70
            denom = tf + k1 * (1.0 - b + b * (doc_len / safe_avg_dl))
            raw_bm25 += idf * ((tf * (k1 + 1.0)) / denom)
            max_possible += idf * 0.55 * ((2.0 * (k1 + 1.0)) / ideal_denom)

    if max_possible <= 0.0:
        return 0.0
    return min(1.0, raw_bm25 / max_possible)


def _find_missing_product_phrase(query: str, chunks: List[RetrievedChunk]) -> Optional[str]:
    """Check if an explicit product phrase (e.g. 'home loan', 'mortgage service') is absent from all retrieved chunks."""
    combined_context = "\n".join(c.text.lower() for c in chunks)
    for cmp_match in _UNSUPPORTED_COMPOUND_PRODUCTS_RE.finditer(query):
        compound = re.sub(r"\s+", " ", cmp_match.group(1).lower()).rstrip("s")
        if compound not in combined_context:
            return cmp_match.group(0)

    for match in _PRODUCT_SPECIFIER_RE.finditer(query):
        modifier = match.group(1).lower()
        noun = match.group(2).lower().rstrip("s")
        if modifier in _GENERIC_MODIFIERS:
            continue
        # Check whether the modifier (e.g. 'home', 'car', 'health', 'stock') appears in retrieved context
        # alongside the financial domain, or whether the exact modifier is completely absent.
        phrase = f"{modifier} {noun}"
        if modifier not in combined_context and phrase not in combined_context:
            return match.group(0)
    return None


class KnowledgeRetriever:
    """Semantic + hybrid retriever with pre-tokenized lexical index, dedup, and relevance gate."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_service: EmbeddingService,
        top_k: int = 4,
        fetch_k: int = 24,
        min_relevance_score: float = 0.52,
        enable_hybrid_search: bool = True,
        enable_deduplication: bool = True,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.top_k = top_k
        self.fetch_k = fetch_k
        self.min_relevance_score = min_relevance_score
        self.enable_hybrid_search = enable_hybrid_search
        self.enable_deduplication = enable_deduplication
        self._cached_corpus: Optional[
            Tuple[List[Tuple[Dict[str, Any], Counter[str], int, str]], Dict[str, float], float, Optional[np.ndarray]]
        ] = None

    def invalidate_cache(self) -> None:
        """Clear pre-tokenized corpus cache after knowledge-base updates."""
        self._cached_corpus = None

    @staticmethod
    def _build_corpus_entry(
        raw_items: List[Dict[str, Any]],
    ) -> Tuple[List[Tuple[Dict[str, Any], Counter[str], int, str]], Dict[str, float], float, Optional[np.ndarray]]:
        tokenized_docs: List[Tuple[Dict[str, Any], Counter[str], int, str]] = []
        df_counts: Counter[str] = Counter()
        total_len = 0

        for item in raw_items:
            tokens = _tokenize(item["text"])
            tf_counter = Counter(tokens)
            dl = len(tokens)
            total_len += dl
            for tok in tf_counter:
                df_counts[tok] += 1
            tokenized_docs.append((item, tf_counter, dl, item["text"].lower()))

        n_docs = max(len(tokenized_docs), 1)
        avg_dl = total_len / n_docs
        idf_map = {
            tok: math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            for tok, df in df_counts.items()
        }

        if raw_items and all(item.get("embedding") is not None for item in raw_items):
            emb_matrix = np.asarray([item["embedding"] for item in raw_items], dtype=np.float32)
            for item in raw_items:
                item.pop("embedding", None)
            return tokenized_docs, idf_map, avg_dl, emb_matrix
        return tokenized_docs, idf_map, avg_dl, None

    def _get_indexed_corpus(
        self, category_filter: Optional[str] = None
    ) -> Tuple[List[Tuple[Dict[str, Any], Counter[str], int, str]], Dict[str, float], float, Optional[np.ndarray]]:
        if category_filter:
            raw_items = self.vector_store.get_all_chunks(
                category_filter=category_filter,
                include_embeddings=True,
            )
            return self._build_corpus_entry(raw_items)
        if self._cached_corpus is None:
            raw_items = self.vector_store.get_all_chunks(include_embeddings=True)
            self._cached_corpus = self._build_corpus_entry(raw_items)
        return self._cached_corpus

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        category_filter: Optional[str] = None,
    ) -> RetrievalResult:
        """Retrieve, hybrid-score, deduplicate, and validate relevant FinBase chunks."""
        start_time = time.perf_counter()
        effective_k = top_k or self.top_k
        effective_filter = (
            category_filter.strip()
            if category_filter and category_filter.strip().lower() not in {"", "all", "all products"}
            else None
        )

        if self.vector_store.count() == 0:
            elapsed = (time.perf_counter() - start_time) * 1000.0
            return RetrievalResult(
                query=query,
                chunks=[],
                sufficient_context=False,
                retrieval_latency_ms=round(elapsed, 2),
                abstention_reason="Vector store is empty; knowledge base has not been indexed.",
            )

        search_query = _expand_query_abbreviations(query)
        query_embedding = self.embedding_service.embed_query(search_query)
        candidates = self.vector_store.query_similar(
            query_embedding=query_embedding,
            n_results=max(self.fetch_k, effective_k * 4),
            category_filter=effective_filter,
        )

        core_tokens = _tokenize(query)
        synonym_tokens = [tok for tok in _tokenize(search_query) if tok not in set(core_tokens)]
        query_tokens = core_tokens
        candidate_map: Dict[str, Dict[str, Any]] = {item["chunk_id"]: item for item in candidates}

        idf_map: Dict[str, float] = {}
        avg_dl = 1.0

        # Hybrid exact cosine + pre-tokenized BM25 augmentation (prevents HNSW misses & unweighted TF bias)
        if self.enable_hybrid_search and (query_tokens or synonym_tokens or query_embedding):
            corpus_items, idf_map, avg_dl, emb_matrix = self._get_indexed_corpus(category_filter=effective_filter)
            exact_scores: Optional[np.ndarray] = None
            if emb_matrix is not None and len(emb_matrix) == len(corpus_items) and len(corpus_items) > 0:
                q_vec = np.asarray(query_embedding, dtype=np.float32)
                if emb_matrix.shape[1] == q_vec.shape[0]:
                    exact_scores = np.clip(emb_matrix @ q_vec, 0.0, 1.0)
                    top_exact_count = min(max(self.fetch_k, effective_k * 4), len(corpus_items))
                    top_exact_indices = np.argpartition(exact_scores, -top_exact_count)[-top_exact_count:]
                    for idx in top_exact_indices:
                        item = corpus_items[int(idx)][0]
                        cid = item["chunk_id"]
                        if cid not in candidate_map:
                            candidate_map[cid] = {
                                "chunk_id": cid,
                                "text": item["text"],
                                "metadata": item["metadata"],
                                "distance": float(1.0 - exact_scores[int(idx)]),
                                "semantic_score": float(exact_scores[int(idx)]),
                            }

            if query_tokens or synonym_tokens:
                lexical_hits = []
                for idx, (item, doc_tf, doc_len, doc_lower) in enumerate(corpus_items):
                    bm25 = _compute_bm25_score(
                        query_tokens,
                        doc_tf,
                        doc_len,
                        avg_dl,
                        idf_map,
                        doc_lower,
                        synonym_tokens=synonym_tokens,
                    )
                    if bm25 >= 0.28:
                        exact_sem = float(exact_scores[idx]) if exact_scores is not None else 0.25
                        lexical_hits.append((bm25, exact_sem, item))
                lexical_hits.sort(key=lambda entry: (round(entry[0], 3), entry[1]), reverse=True)
                for bm25, exact_sem, item in lexical_hits[:15]:
                    cid = item["chunk_id"]
                    if cid not in candidate_map:
                        candidate_map[cid] = {
                            "chunk_id": cid,
                            "text": item["text"],
                            "metadata": item["metadata"],
                            "distance": float(1.0 - exact_sem),
                            "semantic_score": exact_sem,
                            "lexical_score": bm25,
                        }

        scored: List[RetrievedChunk] = []
        for item in candidate_map.values():
            sem_score = float(item.get("semantic_score", 0.0))
            if "lexical_score" in item:
                lex_score = float(item["lexical_score"])
            else:
                text_lower = item["text"].lower()
                doc_tokens = _tokenize(text_lower)
                lex_score = _compute_bm25_score(
                    query_tokens,
                    Counter(doc_tokens),
                    len(doc_tokens),
                    avg_dl,
                    idf_map,
                    text_lower,
                    synonym_tokens=synonym_tokens,
                )

            if self.enable_hybrid_search:
                combined = 0.72 * sem_score + 0.28 * lex_score
                if lex_score >= 0.55 and sem_score >= 0.38:
                    combined = min(1.0, combined + 0.05)
            else:
                combined = sem_score

            scored.append(
                RetrievedChunk(
                    chunk_id=item["chunk_id"],
                    text=item["text"],
                    metadata=item.get("metadata", {}),
                    semantic_score=round(sem_score, 4),
                    lexical_score=round(lex_score, 4),
                    relevance_score=round(min(1.0, combined), 4),
                )
            )

        scored.sort(
            key=lambda c: (
                round(c.relevance_score, 3),
                _CONTENT_TYPE_PRIORITY.get(str(c.metadata.get("content_type", "")), 0),
                c.semantic_score,
            ),
            reverse=True,
        )

        selected: List[RetrievedChunk] = []
        seen_signatures: Set[str] = set()
        for chunk in scored:
            if self.enable_deduplication:
                sig = str(chunk.metadata.get("canonical_signature", chunk.chunk_id))
                if sig in seen_signatures:
                    continue
                seen_signatures.add(sig)
            selected.append(chunk)
            if len(selected) >= effective_k:
                break

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        if not selected:
            return RetrievalResult(
                query=query,
                chunks=[],
                sufficient_context=False,
                chunks_considered=len(scored),
                retrieval_latency_ms=elapsed_ms,
                abstention_reason="No matching chunks returned from vector store.",
            )

        top_sem = max(c.semantic_score for c in selected)
        top_rel = selected[0].relevance_score

        missing_product = _find_missing_product_phrase(query, selected)
        if missing_product is not None:
            return RetrievalResult(
                query=query,
                chunks=selected,
                sufficient_context=False,
                top_semantic_score=round(top_sem, 4),
                top_relevance_score=round(top_rel, 4),
                chunks_considered=len(scored),
                retrieval_latency_ms=elapsed_ms,
                abstention_reason=f"Requested product term ('{missing_product}') is not present in retrieved FinBase policy chunks.",
            )

        sufficient = top_rel >= self.min_relevance_score
        abstention_reason = (
            None
            if sufficient
            else f"Top relevance score ({top_rel:.3f}, semantic={top_sem:.3f}) below threshold ({self.min_relevance_score:.3f})."
        )

        return RetrievalResult(
            query=query,
            chunks=selected,
            sufficient_context=sufficient,
            top_semantic_score=round(top_sem, 4),
            top_relevance_score=round(top_rel, 4),
            chunks_considered=len(scored),
            retrieval_latency_ms=elapsed_ms,
            abstention_reason=abstention_reason,
        )


def build_grounded_context(chunks: List[RetrievedChunk]) -> str:
    """Construct a structured, citation-tagged context string for the LLM."""
    sections: List[str] = []
    for idx, chunk in enumerate(chunks, 1):
        meta = chunk.metadata
        header = (
            f"[Context {idx} | File: {meta.get('source_filename', 'unknown')} | "
            f"Category: {meta.get('document_category', '')} | "
            f"Code: {meta.get('document_code', '')} | "
            f"Effective Date: {meta.get('effective_date', '')} | "
            f"Section: {meta.get('section_title', '')} | "
            f"Page: {meta.get('page_number', 1)} | "
            f"Policy Ref: {meta.get('policy_reference', '')} | "
            f"Relevance: {chunk.relevance_score:.2f}]"
        )
        sections.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(sections)
