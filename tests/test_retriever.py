"""Integration tests for embedding generation, ChromaDB persistence, and hybrid retrieval."""

from pathlib import Path

from app.config import get_settings
from app.services.chunking import chunk_document
from app.services.document_loader import load_pdf_document
from app.services.embeddings import get_embedding_service
from app.services.retriever import KnowledgeRetriever
from app.services.vector_store import ChromaVectorStore


def test_chroma_persistence_across_restart_and_duplicate_prevention(tmp_path: Path):
    settings = get_settings()
    emb = get_embedding_service(settings.embedding_model_name)
    doc = load_pdf_document(settings.data_dir / "sample_1.pdf")
    chunks = chunk_document(doc, chunk_size=700, chunk_overlap=100)
    vectors = emb.embed_documents([c.text for c in chunks])

    store_1 = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_kb")
    count_first = store_1.upsert_document_chunks(
        doc_metadata=doc.metadata,
        chunks=chunks,
        embeddings=vectors,
        chunk_size=700,
        chunk_overlap=100,
    )
    assert count_first == len(chunks)
    assert store_1.is_document_current("sample_1.pdf", str(doc.metadata["document_hash"]), 700, 100)

    # Simulate application restart with a fresh ChromaVectorStore instance pointing to same path
    store_2 = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_kb")
    assert store_2.count() == len(chunks)

    # Re-upserting same document must not create duplicate chunks
    store_2.upsert_document_chunks(
        doc_metadata=doc.metadata,
        chunks=chunks,
        embeddings=vectors,
        chunk_size=700,
        chunk_overlap=100,
    )
    assert store_2.count() == len(chunks)


def test_live_retriever_retrieves_all_six_categories_and_rejects_unsupported():
    settings = get_settings()
    emb = get_embedding_service(settings.embedding_model_name)
    store = ChromaVectorStore(
        persist_dir=settings.vector_store_dir,
        collection_name=settings.chroma_collection_name,
    )
    assert store.count() > 0

    retriever = KnowledgeRetriever(
        vector_store=store,
        embedding_service=emb,
        top_k=settings.top_k,
        fetch_k=settings.retrieval_fetch_k,
        min_relevance_score=settings.min_relevance_score,
        enable_hybrid_search=True,
        enable_deduplication=True,
    )

    sample_queries = [
        ("What is the minimum fixed deposit amount?", "sample_1.pdf"),
        ("How long does failed UPI auto-reversal take?", "sample_2.pdf"),
        ("What is the cashback on the Neo credit card?", "sample_3.pdf"),
        ("What are the credit card cashback benefits?", "sample_3.pdf"),
        ("Does FinBase provide a zero-balance savings account?", "sample_4.pdf"),
        ("What are personal loan foreclosure charges?", "sample_5.pdf"),
        ("Which documents are accepted for KYC?", "sample_6.pdf"),
    ]

    for question, expected_doc in sample_queries:
        res = retriever.retrieve(question)
        assert res.sufficient_context is True, f"Expected sufficient context for: {question}"
        assert res.chunks, f"No chunks returned for: {question}"
        assert res.chunks[0].metadata["source_filename"] == expected_doc

    # Unsupported queries (including mortgage service & stock trading platform) must fail gate safely
    for oos in [
        "Does FinBase offer a 30-year home loan?",
        "What is FinBase's health insurance policy premium?",
        "Does FinBase provide car loans for electric vehicles?",
        "Does FinBase provide a mortgage service?",
        "What are the terms of FinBase's stock trading platform?",
    ]:
        res = retriever.retrieve(oos)
        assert res.sufficient_context is False, f"Expected abstention for: {oos}"

    # Explicit exclusion clause Q&A (eval_10) and casual UPI refund paraphrase must remain grounded
    excl = retriever.retrieve("Does FinBase offer cryptocurrency trading or agricultural farmland loans?")
    assert excl.sufficient_context is True
    assert excl.chunks[0].metadata["source_filename"] == "sample_1.pdf"

    upi_para = retriever.retrieve("How fast do I get my cash back when a UPI transfer fails?")
    assert upi_para.sufficient_context is True
    assert upi_para.chunks[0].metadata["source_filename"] == "sample_2.pdf"


def test_bm25_synonym_stolen_card_and_table_intro_context(tmp_path: Path):
    settings = get_settings()
    emb = get_embedding_service(settings.embedding_model_name)
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma_bm25", collection_name="bm25_test")

    for filename in ("sample_3.pdf", "sample_6.pdf"):
        doc = load_pdf_document(settings.data_dir / filename)
        chunks = chunk_document(doc, chunk_size=500, chunk_overlap=75)
        vecs = emb.embed_documents([c.text for c in chunks])
        store.upsert_document_chunks(doc.metadata, chunks, vecs, chunk_size=500, chunk_overlap=75)

    retriever = KnowledgeRetriever(
        vector_store=store,
        embedding_service=emb,
        top_k=4,
        fetch_k=20,
        min_relevance_score=settings.min_relevance_score,
        enable_hybrid_search=True,
        enable_deduplication=True,
    )

    stolen = retriever.retrieve("My card is stolen. How can I stop it?")
    assert stolen.sufficient_context is True
    assert stolen.chunks[0].metadata["source_filename"] == "sample_6.pdf"
    assert any(term in stolen.chunks[0].text.lower() for term in ("freeze", "block", "lost", "stolen"))

    table_res = retriever.retrieve("Credit Card Operations Standard FB-CCO-004 tokenization fraud scoring chargeback rules")
    assert table_res.sufficient_context is True
    assert table_res.chunks[0].metadata["source_filename"] == "sample_3.pdf"
    combined = "\n".join(c.text for c in table_res.chunks)
    assert "[Structured Table |" in combined
    assert "Context:" in combined
