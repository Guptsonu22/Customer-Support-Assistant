"""Hybrid semantic + lexical retriever with canonical deduplication and relevance gating."""

from __future__ import annotations

import logging
import re
import time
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
)

# Explicit product-specifier pattern: e.g. "home loan", "car loans", "health insurance"
# Used ONLY to verify whether the requested product phrase actually exists in retrieved chunks.
_PRODUCT_SPECIFIER_RE = re.compile(
    r"\b([a-z]+)\s+(loans?|insurances?|mortgages?|policies?|stock\s+prices?|share\s+prices?)\b",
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
        if pattern.search(expanded) and replacement.lower() not in expanded.lower():
            expanded = pattern.sub(replacement, expanded)
    return expanded


def _compute_lexical_score(
    query_tokens: List[str],
    doc_tokens: Set[str],
    doc_lower: str,
) -> float:
    """Compute bounded [0, 1] lexical overlap emphasizing rare codes and numbers."""
    if not query_tokens or not doc_lower:
        return 0.0
    matched_weight = 0.0
    total_weight = 0.0

    for tok in set(query_tokens):
        weight = 1.6 if any(ch.isdigit() for ch in tok) or "-" in tok else 1.0
        total_weight += weight
        if tok in doc_tokens or (len(tok) >= 3 and tok in doc_lower):
            matched_weight += weight

    if total_weight == 0.0:
        return 0.0
    return min(1.0, matched_weight / total_weight)


def _find_missing_product_phrase(query: str, chunks: List[RetrievedChunk]) -> Optional[str]:
    """Check if an explicit product phrase (e.g. 'home loan') is absent from all retrieved chunks."""
    combined_context = "\n".join(c.text.lower() for c in chunks)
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
        self._cached_corpus: Optional[Tuple[List[Tuple[Dict[str, Any], Set[str], str]], Optional[np.ndarray]]] = None

    def invalidate_cache(self) -> None:
        """Clear pre-tokenized corpus cache after knowledge-base updates."""
        self._cached_corpus = None

    @staticmethod
    def _build_corpus_entry(
        raw_items: List[Dict[str, Any]],
    ) -> Tuple[List[Tuple[Dict[str, Any], Set[str], str]], Optional[np.ndarray]]:
        tokenized = [
            (item, set(_tokenize(item["text"])), item["text"].lower())
            for item in raw_items
        ]
        if raw_items and all(item.get("embedding") is not None for item in raw_items):
            emb_matrix = np.asarray([item["embedding"] for item in raw_items], dtype=np.float32)
            # Strip heavy embedding reference after building contiguous float32 matrix
            for item in raw_items:
                item.pop("embedding", None)
            return tokenized, emb_matrix
        return tokenized, None

    def _get_indexed_corpus(
        self, category_filter: Optional[str] = None
    ) -> Tuple[List[Tuple[Dict[str, Any], Set[str], str]], Optional[np.ndarray]]:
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

        query_tokens = _tokenize(search_query)
        candidate_map: Dict[str, Dict[str, Any]] = {item["chunk_id"]: item for item in candidates}

        # Hybrid exact cosine + pre-tokenized lexical augmentation (prevents HNSW search_ef misses)
        if self.enable_hybrid_search and (query_tokens or query_embedding):
            corpus_items, emb_matrix = self._get_indexed_corpus(category_filter=effective_filter)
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

            if query_tokens:
                lexical_hits = []
                for idx, (item, doc_tokens, doc_lower) in enumerate(corpus_items):
                    lex = _compute_lexical_score(query_tokens, doc_tokens, doc_lower)
                    if lex >= 0.45:
                        exact_sem = float(exact_scores[idx]) if exact_scores is not None else 0.25
                        lexical_hits.append((lex, exact_sem, item))
                lexical_hits.sort(key=lambda entry: (round(entry[0], 3), entry[1]), reverse=True)
                for lex, exact_sem, item in lexical_hits[:15]:
                    cid = item["chunk_id"]
                    if cid not in candidate_map:
                        candidate_map[cid] = {
                            "chunk_id": cid,
                            "text": item["text"],
                            "metadata": item["metadata"],
                            "distance": float(1.0 - exact_sem),
                            "semantic_score": exact_sem,
                            "lexical_score": lex,
                        }

        scored: List[RetrievedChunk] = []
        for item in candidate_map.values():
            sem_score = float(item.get("semantic_score", 0.0))
            if "lexical_score" in item:
                lex_score = float(item["lexical_score"])
            else:
                text_lower = item["text"].lower()
                lex_score = _compute_lexical_score(query_tokens, set(_tokenize(text_lower)), text_lower)

            if self.enable_hybrid_search:
                combined = 0.78 * sem_score + 0.22 * lex_score
                if lex_score >= 0.65 and sem_score >= 0.40:
                    combined = min(1.0, combined + 0.04)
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
