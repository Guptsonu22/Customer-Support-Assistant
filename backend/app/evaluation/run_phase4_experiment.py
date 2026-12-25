"""Reproducible Phase 4 controlled experiment comparing chunk size x Top-K across trials.

Guarantees identical dataset, PDFs, LLM model, system prompt, and evaluation metrics,
strictly separating deterministic retrieval-only metrics from repeated live LLM runs,
recording full API telemetry (requests, retries, 429/503 errors, failed calls), measuring
irrelevant-context introduction between Top-K=4 and Top-K=6, and saving each config's
complete results independently under backend/app/evaluation/experiments/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, get_settings
from app.evaluation.evaluate import (
    DEFAULT_DATASET_PATH,
    evaluate_end_to_end_llm,
    evaluate_retrieval_only,
    load_eval_dataset,
)
from app.services.chunking import chunk_document
from app.services.document_loader import load_all_documents
from app.services.embeddings import get_embedding_service
from app.services.llm_service import create_llm_provider
from app.services.rag_pipeline import SYSTEM_PROMPT
from app.services.retriever import KnowledgeRetriever
from app.services.vector_store import ChromaVectorStore

EXPERIMENTS_DIR = Path(__file__).resolve().parent / "experiments"

EXPERIMENT_CONFIGS: List[Dict[str, Any]] = [
    {
        "config_id": "A",
        "name": "chunk500_top4",
        "filename": "config_A_chunk500_top4.json",
        "chunk_size": 500,
        "chunk_overlap": 75,
        "top_k": 4,
    },
    {
        "config_id": "B",
        "name": "chunk500_top6",
        "filename": "config_B_chunk500_top6.json",
        "chunk_size": 500,
        "chunk_overlap": 75,
        "top_k": 6,
    },
    {
        "config_id": "C",
        "name": "chunk700_top4",
        "filename": "config_C_chunk700_top4.json",
        "chunk_size": 700,
        "chunk_overlap": 100,
        "top_k": 4,
    },
    {
        "config_id": "D",
        "name": "chunk700_top6",
        "filename": "config_D_chunk700_top6.json",
        "chunk_size": 700,
        "chunk_overlap": 100,
        "top_k": 6,
    },
]

_SUMMARY_METRIC_KEYS = (
    "answer_correctness",
    "groundedness",
    "citation_accuracy",
    "extraneous_citation_rate",
    "avg_extraneous_citations_per_query",
    "avg_citations_per_query",
    "completeness",
    "numeric_preservation_rate",
    "condition_preservation_rate",
    "abstention_accuracy",
    "hallucination_or_unsupported_rate",
    "avg_total_latency_ms",
    "p95_total_latency_ms",
)


def _aggregate_stats(values: List[float]) -> Dict[str, float]:
    n = len(values)
    mean = sum(values) / max(n, 1)
    variance = sum((v - mean) ** 2 for v in values) / max(n, 1)
    return {
        "mean": round(mean, 4),
        "std": round(math.sqrt(variance), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def _detect_instability(trials: List[Dict[str, Any]]) -> List[str]:
    """Identify accuracy jitter, latency spikes, or upstream 429/503 retries across trials."""
    reasons: List[str] = []
    if len(trials) < 2:
        return reasons

    for key in ("citation_accuracy", "abstention_accuracy", "hallucination_or_unsupported_rate"):
        vals = [t["metrics"][key] for t in trials]
        if max(vals) - min(vals) > 0.0001:
            reasons.append(f"{key} varied ({min(vals):.4f}..{max(vals):.4f})")

    lat_vals = [t["metrics"]["avg_total_latency_ms"] for t in trials]
    if min(lat_vals) > 0 and (max(lat_vals) / min(lat_vals)) >= 1.25:
        reasons.append(f"latency spread >=25% ({min(lat_vals):.1f}ms..{max(lat_vals):.1f}ms)")

    total_retries = sum(t["api_telemetry"]["total_retries"] for t in trials)
    total_failures = sum(t["api_telemetry"]["failed_requests"] for t in trials)
    if total_retries > 0:
        reasons.append(f"{total_retries} upstream retry(s) recorded")
    if total_failures > 0:
        reasons.append(f"{total_failures} failed API request(s) recorded")
    return reasons


def run_single_trial(
    trial_num: int,
    dataset: List[Dict[str, Any]],
    cfg_spec: Dict[str, Any],
    base_cfg: Settings,
    retriever: KnowledgeRetriever,
    delay_seconds: float,
) -> Dict[str, Any]:
    run_cfg = Settings(
        gemini_api_key=base_cfg.gemini_api_key,
        gemini_model=base_cfg.gemini_model,
        llm_timeout_seconds=base_cfg.llm_timeout_seconds,
        llm_temperature=base_cfg.llm_temperature,
        llm_max_output_tokens=base_cfg.llm_max_output_tokens,
        llm_max_retries=4,
        llm_retry_base_seconds=2.0,
        llm_retry_max_seconds=20.0,
        chunk_size=cfg_spec["chunk_size"],
        chunk_overlap=cfg_spec["chunk_overlap"],
        top_k=cfg_spec["top_k"],
    )
    llm_provider = create_llm_provider(run_cfg)
    t0 = time.perf_counter()
    llm_res = evaluate_end_to_end_llm(
        dataset=dataset,
        settings=run_cfg,
        retriever=retriever,
        llm_provider=llm_provider,
        top_k=cfg_spec["top_k"],
        delay_seconds=delay_seconds,
    )
    elapsed_s = round(time.perf_counter() - t0, 2)
    eval_23 = next((q for q in llm_res["per_question"] if q["id"] == "eval_23"), {})
    return {
        "trial": trial_num,
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": elapsed_s,
        "metrics": {k: llm_res[k] for k in _SUMMARY_METRIC_KEYS},
        "evaluated_questions_count": llm_res["evaluated_questions_count"],
        "api_failures_excluded_count": llm_res["api_failures_excluded_count"],
        "eval_23_grounded": eval_23.get("grounded"),
        "eval_23_status": eval_23.get("llm_status"),
        "api_telemetry": llm_res["api_telemetry"],
        "per_question": llm_res["per_question"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled Phase 4 A/B/C/D evaluation experiment.")
    parser.add_argument("--base-trials", type=int, default=2, help="Repeated live LLM trials per config.")
    parser.add_argument("--max-trials", type=int, default=3, help="Extra repeat cap if instability detected.")
    parser.add_argument("--delay-seconds", type=float, default=4.5, help="Delay between live Gemini requests.")
    parser.add_argument("--force", action="store_true", help="Ignore existing independent config JSON files.")
    args = parser.parse_args()

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    base_cfg = get_settings()
    dataset = load_eval_dataset(DEFAULT_DATASET_PATH)
    emb = get_embedding_service(base_cfg.embedding_model_name)
    docs = load_all_documents(base_cfg.data_dir)
    prompt_hash = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        stores_by_chunk_pair: Dict[tuple[int, int], Dict[str, Any]] = {}
        for cfg_spec in EXPERIMENT_CONFIGS:
            out_file = EXPERIMENTS_DIR / cfg_spec["filename"]
            if out_file.exists() and not args.force:
                print(f"SKIP {cfg_spec['config_id']} ({cfg_spec['name']}): {out_file.name} already exists", flush=True)
                continue

            cs = int(cfg_spec["chunk_size"])
            ov = int(cfg_spec["chunk_overlap"])
            top_k = int(cfg_spec["top_k"])
            pair = (cs, ov)

            if pair not in stores_by_chunk_pair:
                t_idx = time.perf_counter()
                store = ChromaVectorStore(Path(tmpdir) / f"idx_{cs}_{ov}", f"phase4_{cs}_{ov}")
                total_chunks = 0
                for doc in docs:
                    chunks = chunk_document(doc, chunk_size=cs, chunk_overlap=ov)
                    vecs = emb.embed_documents([c.text for c in chunks])
                    total_chunks += store.upsert_document_chunks(doc.metadata, chunks, vecs, cs, ov)
                stores_by_chunk_pair[pair] = {
                    "store": store,
                    "total_chunks": total_chunks,
                    "index_build_seconds": round(time.perf_counter() - t_idx, 2),
                }
                print(
                    f"Built isolated index cs={cs}, ov={ov}: {total_chunks} chunks in "
                    f"{stores_by_chunk_pair[pair]['index_build_seconds']}s",
                    flush=True,
                )

            idx_info = stores_by_chunk_pair[pair]
            retriever = KnowledgeRetriever(
                vector_store=idx_info["store"],
                embedding_service=emb,
                top_k=top_k,
                fetch_k=base_cfg.retrieval_fetch_k,
                min_relevance_score=base_cfg.min_relevance_score,
                enable_hybrid_search=base_cfg.enable_hybrid_search,
                enable_deduplication=base_cfg.enable_deduplication,
            )
            # Warm pre-tokenized & exact-cosine cache once before timing retrieval metrics
            retriever._get_indexed_corpus()
            ret_full = evaluate_retrieval_only(dataset=dataset, retriever=retriever, top_k=top_k)

            trials: List[Dict[str, Any]] = []
            for trial_num in range(1, max(1, args.base_trials) + 1):
                print(
                    f"Running Config {cfg_spec['config_id']} ({cfg_spec['name']}) Trial {trial_num}...",
                    flush=True,
                )
                trials.append(
                    run_single_trial(
                        trial_num=trial_num,
                        dataset=dataset,
                        cfg_spec=cfg_spec,
                        base_cfg=base_cfg,
                        retriever=retriever,
                        delay_seconds=args.delay_seconds,
                    )
                )

            instability_reasons = _detect_instability(trials)
            while instability_reasons and len(trials) < args.max_trials:
                next_num = len(trials) + 1
                print(
                    f"Instability detected for Config {cfg_spec['config_id']} ({'; '.join(instability_reasons)}); "
                    f"repeating Trial {next_num}...",
                    flush=True,
                )
                trials.append(
                    run_single_trial(
                        trial_num=next_num,
                        dataset=dataset,
                        cfg_spec=cfg_spec,
                        base_cfg=base_cfg,
                        retriever=retriever,
                        delay_seconds=args.delay_seconds,
                    )
                )
                instability_reasons = _detect_instability(trials)

            agg_metrics = {
                key: _aggregate_stats([float(t["metrics"][key]) for t in trials])
                for key in _SUMMARY_METRIC_KEYS
            }
            agg_telemetry = {
                "api_attempts": sum(t["api_telemetry"]["api_attempts"] for t in trials),
                "successful_requests": sum(t["api_telemetry"]["successful_requests"] for t in trials),
                "failed_requests": sum(t["api_telemetry"]["failed_requests"] for t in trials),
                "internal_retries": sum(t["api_telemetry"]["retry_attempts"] for t in trials),
                "outer_eval_retries": sum(t["api_telemetry"]["outer_eval_retries"] for t in trials),
                "total_retries": sum(t["api_telemetry"]["total_retries"] for t in trials),
                "rate_limit_429_errors": sum(t["api_telemetry"]["rate_limit_429_errors"] for t in trials),
                "service_503_errors": sum(t["api_telemetry"]["service_503_errors"] for t in trials),
                "timeout_errors": sum(t["api_telemetry"]["timeout_errors"] for t in trials),
                "other_errors": sum(t["api_telemetry"]["other_errors"] for t in trials),
                "api_failures_excluded_count": sum(t["api_failures_excluded_count"] for t in trials),
            }

            config_report = {
                "experiment_metadata": {
                    "config_id": cfg_spec["config_id"],
                    "name": cfg_spec["name"],
                    "chunk_size": cs,
                    "chunk_overlap": ov,
                    "top_k": top_k,
                    "total_indexed_chunks": idx_info["total_chunks"],
                    "index_build_seconds": idx_info["index_build_seconds"],
                    "dataset_path": str(DEFAULT_DATASET_PATH.name),
                    "dataset_question_count": len(dataset),
                    "llm_provider": base_cfg.llm_provider,
                    "llm_model": base_cfg.gemini_model,
                    "llm_temperature": base_cfg.llm_temperature,
                    "system_prompt_sha256_prefix": prompt_hash,
                    "embedding_model": base_cfg.embedding_model_name,
                    "trials_executed": len(trials),
                    "instability_flags": instability_reasons,
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                "retrieval_only_metrics": {k: v for k, v in ret_full.items() if k != "per_question"},
                "retrieval_per_question": ret_full["per_question"],
                "live_llm_metrics": {
                    "aggregated": agg_metrics,
                    "api_telemetry_totals": agg_telemetry,
                    "trials": trials,
                },
            }
            out_file.write_text(json.dumps(config_report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"SAVED {out_file.name}: P@K={ret_full['precision_at_k']} R@K={ret_full['recall_at_k']} "
                f"CtxRec={ret_full['context_recall']} IrrelRate={ret_full['irrelevant_context_rate']} "
                f"Tail56Irrel={ret_full['avg_tail_slots_5_6_irrelevant']} | "
                f"AnsCorr={agg_metrics['answer_correctness']['mean']} "
                f"CitAcc={agg_metrics['citation_accuracy']['mean']} "
                f"ExtrCit={agg_metrics['extraneous_citation_rate']['mean']} "
                f"Grounded={agg_metrics['groundedness']['mean']} "
                f"Ok/Fail/Ret={agg_telemetry['successful_requests']}/{agg_telemetry['failed_requests']}/"
                f"{agg_telemetry['total_retries']}",
                flush=True,
            )

    # Assemble cross-configuration comparison summary from saved independent files
    summary_rows: List[Dict[str, Any]] = []
    for cfg_spec in EXPERIMENT_CONFIGS:
        out_file = EXPERIMENTS_DIR / cfg_spec["filename"]
        if not out_file.exists():
            continue
        data = json.loads(out_file.read_text(encoding="utf-8"))
        ret = data["retrieval_only_metrics"]
        agg = data["live_llm_metrics"]["aggregated"]
        tel = data["live_llm_metrics"]["api_telemetry_totals"]
        summary_rows.append(
            {
                "config_id": cfg_spec["config_id"],
                "name": cfg_spec["name"],
                "chunk_size": cfg_spec["chunk_size"],
                "chunk_overlap": cfg_spec["chunk_overlap"],
                "top_k": cfg_spec["top_k"],
                "total_chunks": data["experiment_metadata"]["total_indexed_chunks"],
                "trials_executed": data["experiment_metadata"]["trials_executed"],
                "retrieval_only_metrics": ret,
                "live_llm_aggregated": agg,
                "api_telemetry_totals": tel,
                "report_file": cfg_spec["filename"],
            }
        )

    summary_path = EXPERIMENTS_DIR / "phase4_comparison_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "model": base_cfg.gemini_model,
                "system_prompt_sha256_prefix": prompt_hash,
                "configs": summary_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Comparison summary written to {summary_path}")


if __name__ == "__main__":
    main()
