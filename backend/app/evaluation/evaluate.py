"""Reproducible RAG evaluation runner for retrieval, abstention, config comparison, and optional LLM checks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, get_settings
from app.evaluation.metrics import (
    context_precision_at_k,
    context_recall_at_k,
    hit_rate_at_k,
    keyword_coverage,
    ndcg_at_k,
    numeric_groundedness,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    section_hit_at_k,
)
from app.services.conversation_service import ConversationService
from app.services.embeddings import get_embedding_service
from app.services.llm_service import (
    BaseLLMProvider,
    LLMError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    create_llm_provider,
)
from app.services.rag_pipeline import RAGPipeline
from app.services.retriever import KnowledgeRetriever
from app.services.vector_store import ChromaVectorStore

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = EVAL_DIR / "test_questions.json"
DEFAULT_REPORT_PATH = EVAL_DIR / "evaluation_report.json"


def load_eval_dataset(path: Path = DEFAULT_DATASET_PATH) -> List[Dict[str, Any]]:
    """Load the verified FinBase evaluation dataset."""
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_retrieval_only(
    dataset: List[Dict[str, Any]],
    retriever: KnowledgeRetriever,
    top_k: int,
) -> Dict[str, Any]:
    """Evaluate retrieval precision, recall, MRR, section hit rate, and abstention gate."""
    conv = ConversationService(max_turns=6)
    question_lookup = {item["id"]: item for item in dataset}

    per_question: List[Dict[str, Any]] = []
    answerable_precisions: List[float] = []
    answerable_recalls: List[float] = []
    answerable_hits: List[float] = []
    answerable_mrrs: List[float] = []
    answerable_ndcgs: List[float] = []
    answerable_cp: List[float] = []
    answerable_cr: List[float] = []
    answerable_section_hits: List[float] = []
    latencies: List[float] = []

    in_scope_allowed = 0
    in_scope_total = 0
    out_of_scope_rejected = 0
    out_of_scope_total = 0
    total_returned_chunks = 0
    total_relevant_chunks = 0
    total_irrelevant_chunks = 0
    total_tail_5_6_irrel = 0
    total_context_chars = 0

    for item in dataset:
        qid = item["id"]
        raw_question = item["question"]
        follow_up_of = item.get("follow_up_of")
        query_to_run = raw_question

        if follow_up_of and follow_up_of in question_lookup:
            session_id = f"eval_{follow_up_of}"
            conv.clear_session(session_id)
            conv.ensure_session(session_id)
            prior = question_lookup[follow_up_of]
            conv.add_exchange(session_id, prior["question"], prior["expected_answer"])
            query_to_run = conv.rewrite_query(session_id, raw_question)

        res = retriever.retrieve(query=query_to_run, top_k=top_k)
        latencies.append(res.retrieval_latency_ms)

        retrieved_docs = [str(c.metadata.get("source_filename", "")) for c in res.chunks]
        retrieved_items = [
            {
                "document": str(c.metadata.get("source_filename", "")),
                "section": str(c.metadata.get("section_title", "")),
                "page": int(c.metadata.get("page_number", 1)),
                "relevance_score": c.relevance_score,
                "semantic_score": c.semantic_score,
                "lexical_score": c.lexical_score,
                "text": c.text,
            }
            for c in res.chunks
        ]

        expected_abstention = bool(item.get("expected_abstention", False))
        expected_sources = item.get("expected_sources", [])
        expected_sections = item.get("expected_sections", [])

        row: Dict[str, Any] = {
            "id": qid,
            "category": item.get("category"),
            "question": raw_question,
            "rewritten_query": query_to_run if query_to_run != raw_question else None,
            "expected_abstention": expected_abstention,
            "sufficient_context_predicted": res.sufficient_context,
            "top_semantic_score": res.top_semantic_score,
            "top_relevance_score": res.top_relevance_score,
            "retrieval_latency_ms": res.retrieval_latency_ms,
            "retrieved_sources": [
                {
                    "document": it["document"],
                    "section": it["section"],
                    "page": it["page"],
                    "relevance_score": it["relevance_score"],
                    "semantic_score": it["semantic_score"],
                }
                for it in retrieved_items
            ],
        }

        if expected_abstention:
            out_of_scope_total += 1
            if not res.sufficient_context:
                out_of_scope_rejected += 1
            row["abstention_gate_correct"] = not res.sufficient_context
        else:
            in_scope_total += 1
            if res.sufficient_context:
                in_scope_allowed += 1
            p_k = precision_at_k(retrieved_docs, expected_sources, top_k)
            r_k = recall_at_k(retrieved_docs, expected_sources, top_k)
            h_k = hit_rate_at_k(retrieved_docs, expected_sources, top_k)
            rr = reciprocal_rank(retrieved_docs, expected_sources, top_k)
            sec_hit = section_hit_at_k(retrieved_items, expected_sources, expected_sections, top_k)

            binary_rels = [1 if d in expected_sources else 0 for d in retrieved_docs[:top_k]]
            graded_rels: List[float] = []
            for it in retrieved_items[:top_k]:
                in_doc = it["document"] in expected_sources
                sec_l = it["section"].lower()
                txt_l = it["text"].lower()
                has_sec = (not expected_sections) or any(
                    es.lower() in sec_l or es.lower() in txt_l for es in expected_sections
                )
                if in_doc and has_sec:
                    graded_rels.append(1.0)
                elif in_doc:
                    graded_rels.append(0.5)
                else:
                    graded_rels.append(0.0)
            ideal_pool = list(graded_rels)
            if not any(g == 1.0 for g in ideal_pool):
                ideal_pool.append(1.0)
            ndcg = ndcg_at_k(ideal_pool, top_k) if any(binary_rels) else 0.0
            cp = context_precision_at_k(binary_rels, top_k)
            cr = context_recall_at_k(retrieved_items, expected_sources, expected_sections, top_k)

            answerable_precisions.append(p_k)
            answerable_recalls.append(r_k)
            answerable_hits.append(h_k)
            answerable_mrrs.append(rr)
            answerable_ndcgs.append(ndcg)
            answerable_cp.append(cp)
            answerable_cr.append(cr)
            answerable_section_hits.append(sec_hit)

            returned_count = len(retrieved_docs[:top_k])
            rel_count = sum(1 for d in retrieved_docs[:top_k] if d in expected_sources)
            irrel_count = returned_count - rel_count
            tail_irrel = sum(1 for d in retrieved_docs[4:top_k] if d not in expected_sources)
            ctx_chars = sum(len(c.text) for c in res.chunks)
            total_returned_chunks += returned_count
            total_relevant_chunks += rel_count
            total_irrelevant_chunks += irrel_count
            total_tail_5_6_irrel += tail_irrel
            total_context_chars += ctx_chars

            row["precision_at_k"] = round(p_k, 4)
            row["recall_at_k"] = round(r_k, 4)
            row["hit_rate_at_k"] = round(h_k, 4)
            row["reciprocal_rank"] = round(rr, 4)
            row["ndcg_at_k"] = round(ndcg, 4)
            row["context_precision"] = round(cp, 4)
            row["context_recall"] = round(cr, 4)
            row["section_hit"] = round(sec_hit, 4)
            row["relevant_chunks_count"] = rel_count
            row["irrelevant_chunks_count"] = irrel_count
            row["tail_slots_5_6_irrelevant"] = tail_irrel
            row["context_chars"] = ctx_chars
            row["abstention_gate_correct"] = res.sufficient_context

        per_question.append(row)

    total_questions = len(dataset)
    gate_correct = in_scope_allowed + out_of_scope_rejected

    return {
        "top_k": top_k,
        "hybrid_search": retriever.enable_hybrid_search,
        "deduplication": retriever.enable_deduplication,
        "min_relevance_score": retriever.min_relevance_score,
        "evaluation_question_count": total_questions,
        "answerable_count": in_scope_total,
        "unanswerable_count": out_of_scope_total,
        "precision_at_k": round(sum(answerable_precisions) / max(len(answerable_precisions), 1), 4),
        "recall_at_k": round(sum(answerable_recalls) / max(len(answerable_recalls), 1), 4),
        "hit_rate_at_k": round(sum(answerable_hits) / max(len(answerable_hits), 1), 4),
        "mrr": round(sum(answerable_mrrs) / max(len(answerable_mrrs), 1), 4),
        "ndcg_at_k": round(sum(answerable_ndcgs) / max(len(answerable_ndcgs), 1), 4),
        "context_precision": round(sum(answerable_cp) / max(len(answerable_cp), 1), 4),
        "context_recall": round(sum(answerable_cr) / max(len(answerable_cr), 1), 4),
        "section_hit_rate": round(sum(answerable_section_hits) / max(len(answerable_section_hits), 1), 4),
        "in_scope_gate_pass_rate": round(in_scope_allowed / max(in_scope_total, 1), 4),
        "out_of_scope_gate_rejection_rate": round(out_of_scope_rejected / max(out_of_scope_total, 1), 4),
        "abstention_gate_accuracy": round(gate_correct / max(total_questions, 1), 4),
        "avg_chunks_returned": round(total_returned_chunks / max(in_scope_total, 1), 2),
        "avg_relevant_chunks": round(total_relevant_chunks / max(in_scope_total, 1), 2),
        "avg_irrelevant_chunks": round(total_irrelevant_chunks / max(in_scope_total, 1), 2),
        "irrelevant_context_rate": round(total_irrelevant_chunks / max(total_returned_chunks, 1), 4),
        "avg_tail_slots_5_6_irrelevant": round(total_tail_5_6_irrel / max(in_scope_total, 1), 2),
        "avg_context_chars": round(total_context_chars / max(in_scope_total, 1), 1),
        "avg_retrieval_latency_ms": round(sum(latencies) / max(len(latencies), 1), 2),
        "p95_retrieval_latency_ms": round(percentile(latencies, 95), 2),
        "per_question": per_question,
    }


def evaluate_end_to_end_llm(
    dataset: List[Dict[str, Any]],
    settings: Settings,
    retriever: KnowledgeRetriever,
    llm_provider: BaseLLMProvider,
    top_k: int,
    delay_seconds: float = 4.5,
) -> Dict[str, Any]:
    """Run full RAG answer generation with pacing, retry telemetry, and strict failure exclusion."""
    conv = ConversationService(max_turns=settings.max_conversation_turns)
    pipeline = RAGPipeline(
        settings=settings,
        retriever=retriever,
        llm_provider=llm_provider,
        conversation_service=conv,
    )
    start_telemetry = llm_provider.get_telemetry()

    per_question: List[Dict[str, Any]] = []
    numeric_scores: List[float] = []
    condition_scores: List[float] = []
    completeness_scores: List[float] = []
    correctness_scores: List[float] = []
    groundedness_scores: List[float] = []
    citation_hits: List[float] = []
    extraneous_citation_flags: List[float] = []
    extraneous_citation_counts: List[int] = []
    total_citation_counts: List[int] = []
    hallucination_flags: List[float] = []
    abstention_correct = 0
    evaluated_total_count = 0
    evaluated_answerable_count = 0
    gate_abstained_without_llm = 0
    api_failed_requests = 0
    failed_429_questions = 0
    failed_503_or_provider_questions = 0
    failed_timeout_questions = 0
    outer_retry_attempts = 0
    total_latencies: List[float] = []
    llm_calls_made = 0

    for item in dataset:
        qid = item["id"]
        follow_up_of = item.get("follow_up_of")
        session_id = f"e2e_{follow_up_of or qid}"
        expected_abstention = bool(item.get("expected_abstention", False))

        if llm_calls_made > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)

        response = None
        failure_status: Optional[str] = None
        failure_detail: Optional[str] = None
        for retry_idx in range(3):
            try:
                response = pipeline.answer_question(
                    question=item["question"],
                    conversation_id=session_id,
                    top_k=top_k,
                )
                break
            except LLMRateLimitError as exc:
                if retry_idx < 2:
                    outer_retry_attempts += 1
                    wait_s = float(exc.retry_after_seconds or 35)
                    time.sleep(min(wait_s + 1.0, 45.0))
                else:
                    failure_status = "failed_429_quota"
                    failure_detail = str(exc)
            except LLMTimeoutError as exc:
                if retry_idx < 2:
                    outer_retry_attempts += 1
                    time.sleep(10.0 * (retry_idx + 1))
                else:
                    failure_status = "failed_timeout"
                    failure_detail = str(exc)
            except (LLMProviderError, LLMError) as exc:
                if retry_idx < 2:
                    outer_retry_attempts += 1
                    time.sleep(15.0 * (retry_idx + 1))
                else:
                    failure_status = "failed_503_or_provider"
                    failure_detail = str(exc)

        # Never treat 429, 503, or timeout failures as successful answer evaluations or abstentions
        if response is None:
            api_failed_requests += 1
            if failure_status == "failed_429_quota":
                failed_429_questions += 1
            elif failure_status == "failed_timeout":
                failed_timeout_questions += 1
            else:
                failed_503_or_provider_questions += 1
            per_question.append(
                {
                    "id": qid,
                    "expected_abstention": expected_abstention,
                    "llm_status": failure_status or "failed_error",
                    "excluded_from_success_metrics": True,
                    "error": failure_detail,
                }
            )
            continue

        evaluated_total_count += 1
        called_llm = bool(
            response.diagnostics
            and response.diagnostics.total_latency_ms > response.diagnostics.retrieval_latency_ms + 80
        )
        if called_llm:
            llm_calls_made += 1
        elif not response.grounded:
            gate_abstained_without_llm += 1
        total_ms = response.diagnostics.total_latency_ms if response.diagnostics else 0.0
        total_latencies.append(total_ms)

        abstained = not response.grounded

        if expected_abstention:
            is_correct_abstain = abstained and len(response.sources) == 0
            if is_correct_abstain:
                abstention_correct += 1
            hallucination_flags.append(0.0 if is_correct_abstain else 1.0)
            groundedness_scores.append(1.0 if is_correct_abstain else 0.0)
            citation_hits.append(1.0 if len(response.sources) == 0 else 0.0)
            per_question.append(
                {
                    "id": qid,
                    "expected_abstention": True,
                    "llm_status": "succeeded" if called_llm else "gate_abstained",
                    "excluded_from_success_metrics": False,
                    "abstained": abstained,
                    "sources_count": len(response.sources),
                    "correct": is_correct_abstain,
                    "answer": response.answer,
                    "total_latency_ms": total_ms,
                }
            )
            continue

        evaluated_answerable_count += 1
        if not abstained:
            abstention_correct += 1

        num_cov = keyword_coverage(response.answer, item.get("expected_numbers", []))
        cond_cov = keyword_coverage(response.answer, item.get("expected_conditions", []))
        completeness = 0.6 * num_cov + 0.4 * cond_cov if (item.get("expected_numbers") or item.get("expected_conditions")) else 1.0

        # Semantic similarity between generated answer and verified expected answer
        ans_vec = retriever.embedding_service.embed_query(response.answer)
        exp_vec = retriever.embedding_service.embed_query(item["expected_answer"])
        sem_sim = max(0.0, min(1.0, sum(a * b for a, b in zip(ans_vec, exp_vec, strict=False))))
        correctness = (0.5 * sem_sim + 0.5 * completeness) if not abstained else 0.0

        # Numeric groundedness against retrieved source chunks/excerpts (using rewritten query if follow-up)
        ground_query = (
            response.diagnostics.rewritten_query
            if response.diagnostics and response.diagnostics.rewritten_query
            else item["question"]
        )
        retrieved_check = retriever.retrieve(ground_query, top_k=top_k)
        retrieved_texts = [c.text for c in retrieved_check.chunks]
        ground_info = numeric_groundedness(response.answer, retrieved_texts, question=item["question"])
        has_unsupported = len(ground_info["unsupported_numbers"]) > 0

        cited_docs = {src.document for src in response.sources}
        expected_docs = set(item.get("expected_sources", []))
        cit_acc = 1.0 if (cited_docs & expected_docs) else 0.0
        extraneous_docs = sorted(cited_docs - expected_docs) if response.sources else []
        has_extraneous_cit = 1.0 if extraneous_docs else 0.0

        numeric_scores.append(num_cov)
        condition_scores.append(cond_cov)
        completeness_scores.append(completeness)
        correctness_scores.append(correctness)
        groundedness_scores.append(ground_info["grounded_ratio"])
        citation_hits.append(cit_acc)
        extraneous_citation_flags.append(has_extraneous_cit)
        extraneous_citation_counts.append(len(extraneous_docs))
        total_citation_counts.append(len(response.sources))
        hallucination_flags.append(1.0 if has_unsupported else 0.0)

        per_question.append(
            {
                "id": qid,
                "expected_abstention": False,
                "llm_status": "succeeded" if called_llm else "gate_abstained",
                "excluded_from_success_metrics": False,
                "grounded": response.grounded,
                "answer_correctness": round(correctness, 4),
                "semantic_answer_similarity": round(sem_sim, 4),
                "completeness": round(completeness, 4),
                "groundedness": ground_info["grounded_ratio"],
                "unsupported_numbers": ground_info["unsupported_numbers"],
                "numeric_preservation": round(num_cov, 4),
                "condition_preservation": round(cond_cov, 4),
                "citation_match": cit_acc,
                "cited_documents": sorted(cited_docs),
                "extraneous_cited_documents": extraneous_docs,
                "citations_count": len(response.sources),
                "answer": response.answer,
                "total_latency_ms": total_ms,
            }
        )

    end_telemetry = llm_provider.get_telemetry()
    tel_delta = {
        key: max(0, end_telemetry.get(key, 0) - start_telemetry.get(key, 0))
        for key in (
            "api_attempts",
            "successful_requests",
            "failed_requests",
            "retry_attempts",
            "rate_limit_429_errors",
            "service_503_errors",
            "timeout_errors",
            "other_errors",
        )
    }
    tel_delta["outer_eval_retries"] = outer_retry_attempts
    tel_delta["total_retries"] = tel_delta["retry_attempts"] + outer_retry_attempts
    tel_delta["api_failed_questions"] = api_failed_requests
    tel_delta["failed_429_questions"] = failed_429_questions
    tel_delta["failed_503_or_provider_questions"] = failed_503_or_provider_questions
    tel_delta["failed_timeout_questions"] = failed_timeout_questions
    tel_delta["evaluated_questions_succeeded"] = evaluated_total_count
    tel_delta["gate_abstained_without_llm_calls"] = gate_abstained_without_llm
    total_api_outcomes = tel_delta["successful_requests"] + tel_delta["failed_requests"]
    tel_delta["request_success_rate"] = round(
        tel_delta["successful_requests"] / max(total_api_outcomes, 1), 4
    )

    return {
        "assessment_mode": "automated_similarity_and_rule_checks",
        "llm_provider": llm_provider.provider_name,
        "llm_model": llm_provider.model_name,
        "total_dataset_questions": len(dataset),
        "evaluated_questions_count": evaluated_total_count,
        "evaluated_answerable_count": evaluated_answerable_count,
        "api_failures_excluded_count": api_failed_requests,
        "answer_correctness": round(sum(correctness_scores) / max(len(correctness_scores), 1), 4),
        "groundedness": round(sum(groundedness_scores) / max(len(groundedness_scores), 1), 4),
        "citation_accuracy": round(sum(citation_hits) / max(len(citation_hits), 1), 4),
        "extraneous_citation_rate": round(sum(extraneous_citation_flags) / max(len(extraneous_citation_flags), 1), 4),
        "avg_extraneous_citations_per_query": round(
            sum(extraneous_citation_counts) / max(len(extraneous_citation_counts), 1), 2
        ),
        "avg_citations_per_query": round(sum(total_citation_counts) / max(len(total_citation_counts), 1), 2),
        "completeness": round(sum(completeness_scores) / max(len(completeness_scores), 1), 4),
        "numeric_preservation_rate": round(sum(numeric_scores) / max(len(numeric_scores), 1), 4),
        "condition_preservation_rate": round(sum(condition_scores) / max(len(condition_scores), 1), 4),
        "abstention_accuracy": round(abstention_correct / max(evaluated_total_count, 1), 4),
        "hallucination_or_unsupported_rate": round(sum(hallucination_flags) / max(len(hallucination_flags), 1), 4),
        "avg_total_latency_ms": round(sum(total_latencies) / max(len(total_latencies), 1), 2),
        "p95_total_latency_ms": round(percentile(total_latencies, 95), 2),
        "api_telemetry": tel_delta,
        "per_question": per_question,
    }


def compare_retrieval_configurations(
    dataset: List[Dict[str, Any]],
    vector_store: ChromaVectorStore,
    embedding_service: Any,
    min_relevance_score: float,
) -> List[Dict[str, Any]]:
    """Benchmark retrieval configurations across dense-only, dedup, hybrid, and top_k."""
    configs = [
        {"name": "dense_only_top4_no_dedup", "top_k": 4, "hybrid": False, "dedup": False},
        {"name": "dense_dedup_top4", "top_k": 4, "hybrid": False, "dedup": True},
        {"name": "hybrid_dedup_top4_default", "top_k": 4, "hybrid": True, "dedup": True},
        {"name": "hybrid_dedup_top6", "top_k": 6, "hybrid": True, "dedup": True},
    ]
    results = []
    for cfg in configs:
        ret = KnowledgeRetriever(
            vector_store=vector_store,
            embedding_service=embedding_service,
            top_k=cfg["top_k"],
            fetch_k=24,
            min_relevance_score=min_relevance_score,
            enable_hybrid_search=cfg["hybrid"],
            enable_deduplication=cfg["dedup"],
        )
        summary = evaluate_retrieval_only(dataset, ret, top_k=cfg["top_k"])
        results.append(
            {
                "config_name": cfg["name"],
                "top_k": cfg["top_k"],
                "hybrid_search": cfg["hybrid"],
                "deduplication": cfg["dedup"],
                "precision_at_k": summary["precision_at_k"],
                "recall_at_k": summary["recall_at_k"],
                "hit_rate_at_k": summary["hit_rate_at_k"],
                "mrr": summary["mrr"],
                "ndcg_at_k": summary["ndcg_at_k"],
                "context_precision": summary["context_precision"],
                "context_recall": summary["context_recall"],
                "section_hit_rate": summary["section_hit_rate"],
                "abstention_gate_accuracy": summary["abstention_gate_accuracy"],
                "avg_retrieval_latency_ms": summary["avg_retrieval_latency_ms"],
            }
        )
    return results


def run_evaluation(
    settings: Optional[Settings] = None,
    retriever: Optional[KnowledgeRetriever] = None,
    llm_provider: Optional[BaseLLMProvider] = None,
    run_llm_eval: bool = False,
    compare_configs: bool = True,
    top_k_override: Optional[int] = None,
    save_report: bool = True,
    llm_delay_seconds: float = 4.5,
) -> Dict[str, Any]:
    """Run complete reproducible RAG evaluation and optionally save report JSON."""
    cfg = settings or get_settings()
    dataset = load_eval_dataset()
    embedding_service = get_embedding_service(cfg.embedding_model_name)
    vector_store = ChromaVectorStore(
        persist_dir=cfg.vector_store_dir,
        collection_name=cfg.chroma_collection_name,
    )
    active_retriever = retriever or KnowledgeRetriever(
        vector_store=vector_store,
        embedding_service=embedding_service,
        top_k=top_k_override or cfg.top_k,
        fetch_k=cfg.retrieval_fetch_k,
        min_relevance_score=cfg.min_relevance_score,
        enable_hybrid_search=cfg.enable_hybrid_search,
        enable_deduplication=cfg.enable_deduplication,
    )
    effective_k = top_k_override or cfg.top_k

    start_time = time.perf_counter()
    retrieval_metrics = evaluate_retrieval_only(dataset, active_retriever, top_k=effective_k)

    config_comparison = (
        compare_retrieval_configurations(
            dataset=dataset,
            vector_store=vector_store,
            embedding_service=embedding_service,
            min_relevance_score=cfg.min_relevance_score,
        )
        if compare_configs
        else []
    )

    provider = llm_provider or create_llm_provider(cfg)
    if run_llm_eval and provider.is_configured():
        answer_eval = evaluate_end_to_end_llm(
            dataset=dataset,
            settings=cfg,
            retriever=active_retriever,
            llm_provider=provider,
            top_k=effective_k,
            delay_seconds=llm_delay_seconds,
        )
        answer_status = "completed"
    elif run_llm_eval and not provider.is_configured():
        answer_eval = {
            "status": "skipped_missing_api_key",
            "reason": "GEMINI_API_KEY is not configured; automated LLM answer metrics were not fabricated.",
        }
        answer_status = "skipped_missing_api_key"
    else:
        answer_eval = {
            "status": "skipped_retrieval_only",
            "reason": "Run with --with-llm and GEMINI_API_KEY configured to execute live Gemini answer evaluation.",
        }
        answer_status = "skipped_retrieval_only"

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(DEFAULT_DATASET_PATH.name),
        "operational_metrics": {
            "indexed_chunks": vector_store.count(),
            "indexed_documents": len(vector_store.get_manifest_documents()),
            "evaluation_question_count": len(dataset),
            "avg_retrieval_latency_ms": retrieval_metrics["avg_retrieval_latency_ms"],
            "p95_retrieval_latency_ms": retrieval_metrics["p95_retrieval_latency_ms"],
            "evaluation_runtime_seconds": round(time.perf_counter() - start_time, 2),
        },
        "retrieval_evaluation": {
            k: v for k, v in retrieval_metrics.items() if k != "per_question"
        },
        "answer_evaluation_status": answer_status,
        "answer_evaluation": answer_eval,
        "configuration_comparison": config_comparison,
        "per_question_retrieval": retrieval_metrics["per_question"],
        "limitations": [
            "Automated retrieval metrics verify source document and section coverage objectively against verified PDFs.",
            "If GEMINI_API_KEY is absent, end-to-end LLM answer metrics are explicitly marked skipped rather than mocked or fabricated.",
            "Unanswerable queries mentioning overlapping banking terms (e.g., 'home loan' vs 'Personal Loans') rely on both retrieval relevance thresholding and strict LLM product-isolation rules.",
        ],
    }

    if save_report:
        DEFAULT_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinBase RAG evaluation suite.")
    parser.add_argument("--with-llm", action="store_true", help="Include live Gemini answer evaluation.")
    parser.add_argument("--no-compare", action="store_true", help="Skip configuration comparison.")
    parser.add_argument("--top-k", type=int, default=None, help="Override top_k.")
    parser.add_argument("--delay-seconds", type=float, default=4.5, help="Delay between live LLM calls for Free Tier pacing.")
    args = parser.parse_args()

    report = run_evaluation(
        run_llm_eval=args.with_llm,
        compare_configs=not args.no_compare,
        top_k_override=args.top_k,
        save_report=True,
        llm_delay_seconds=args.delay_seconds,
    )
    summary = {
        "operational_metrics": report["operational_metrics"],
        "retrieval_evaluation": report["retrieval_evaluation"],
        "answer_evaluation_status": report["answer_evaluation_status"],
        "configuration_comparison": report["configuration_comparison"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
