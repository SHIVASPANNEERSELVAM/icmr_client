"""Pytest suite for PDF extraction, entity extraction, KG insertion, retrieval, and FastAPI endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.extraction.entity_extractor import ClinicalEntityExtractor
from app.graph.local_graph_store import LocalGraphStore
from app.ingestion.manifest import DocumentManifest, DocumentRecord
from app.ingestion.pdf_extractor import PDFExtractor
from app.main import app


@pytest.fixture
def sample_pdf_record(tmp_path: Path) -> DocumentRecord:
    pdf_path = tmp_path / "test_hypertension_stw.pdf"
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "ESSENTIAL HYPERTENSION IN ADULTS\n\n"
        "Symptoms: headache, dizziness, chest pain.\n"
        "Investigations: serum creatinine, electrocardiogram, fasting blood glucose.\n"
        "1. Measure blood pressure on two separate occasions.\n"
        "2. Initiate amlodipine or enalapril as first-line antihypertensive medication.\n",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "FOLLOW-UP AND CONTRAINDICATIONS\n\n"
        "Contraindications: enalapril is contraindicated in pregnancy and angioedema.\n"
        "Follow-up: review blood pressure every 4 weeks and monitor serum potassium.\n",
    )
    doc.save(str(pdf_path))
    doc.close()

    return DocumentRecord(
        doc_id="icmr_test_htn",
        title="Essential Hypertension in Adults",
        specialty="Cardiology",
        official_url="https://stw.icmr.org.in/test_htn.pdf",
        local_path=str(pdf_path),
        sha256="testsha256",
        status="downloaded",
    )


def test_pdf_extraction_preserves_page_numbers(tmp_path: Path, sample_pdf_record: DocumentRecord) -> None:
    manifest = DocumentManifest(manifest_path=tmp_path / "manifest.json")
    manifest.upsert(sample_pdf_record)
    extractor = PDFExtractor(manifest=manifest)
    extractor.processed_dir = tmp_path / "processed"
    extractor.processed_dir.mkdir(parents=True, exist_ok=True)

    extracted = extractor.extract_document(sample_pdf_record)
    assert extracted is not None
    assert extracted.page_count == 2
    assert extracted.pages[0].page_number == 1
    assert extracted.pages[1].page_number == 2
    assert any(p.page_number == 1 for p in extracted.pages[0].passages)
    assert any(p.page_number == 2 for p in extracted.pages[1].passages)


def test_entity_and_relationship_extraction(tmp_path: Path, sample_pdf_record: DocumentRecord) -> None:
    manifest = DocumentManifest(manifest_path=tmp_path / "manifest.json")
    extractor = PDFExtractor(manifest=manifest)
    extractor.processed_dir = tmp_path / "processed"
    extractor.processed_dir.mkdir(parents=True, exist_ok=True)
    extracted = extractor.extract_document(sample_pdf_record)
    assert extracted is not None

    ner = ClinicalEntityExtractor()
    res = ner.extract_document(extracted)
    labels = {e.label for e in res.entities}
    names = {e.canonical_name for e in res.entities}
    rel_types = {r.rel_type for r in res.relationships}

    assert "Symptom" in labels
    assert "Medication" in labels
    assert "amlodipine" in names or "enalapril" in names
    assert len(res.clinical_steps) >= 2
    assert "MENTIONS" in rel_types
    assert "TREATED_WITH" in rel_types


def test_local_graph_store_idempotent_merge(tmp_path: Path) -> None:
    store = LocalGraphStore(db_path=tmp_path / "test_kg.db")
    nodes = [
        {"node_id": "disease:hypertension", "name": "Hypertension", "canonical_name": "hypertension"},
        {"node_id": "medication:amlodipine", "name": "Amlodipine", "canonical_name": "amlodipine"},
    ]
    store.upsert_nodes_batch("Disease", [nodes[0]])
    store.upsert_nodes_batch("Medication", [nodes[1]])
    store.upsert_nodes_batch("Disease", [nodes[0]])  # duplicate MERGE

    store.upsert_relationships_batch(
        "TREATED_WITH",
        [{"source_id": "disease:hypertension", "target_id": "medication:amlodipine", "props": {"page_number": 1}}],
    )
    stats = store.get_statistics()
    assert stats["total_nodes"] == 2
    assert stats["total_relationships"] == 1
    neighbors = store.get_neighbors("disease:hypertension")
    assert len(neighbors["edges"]) == 1


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_stats = client.get("/api/stats")
    assert r_stats.status_code == 200
    assert "graph" in r_stats.json()

    r_docs = client.get("/api/documents")
    assert r_docs.status_code == 200

    r_gstats = client.get("/api/graph/statistics")
    assert r_gstats.status_code == 200
    assert "threshold_achieved" in r_gstats.json()

    r_eval = client.get("/api/evaluation/results")
    assert r_eval.status_code == 200

    r_logs = client.get("/api/ingestion/logs")
    assert r_logs.status_code == 200

    # Validation check on /api/ask
    r_bad = client.post("/api/ask", json={"question": "hi"})
    assert r_bad.status_code == 422

    # Abstention check on unrelated/out-of-scope query
    r_abs = client.post("/api/ask", json={"question": "What is the ICMR dosage for Martian xenobiotic radiation sickness?"})
    assert r_abs.status_code == 200
    assert r_abs.json()["abstained"] is True


def test_negation_and_contraindication_extraction() -> None:
    from app.ingestion.pdf_extractor import ExtractedDocument, ExtractedPage, ExtractedPassage

    passage = ExtractedPassage(
        passage_id="p_neg_1",
        doc_id="doc_neg",
        doc_title="Dengue Fever",
        official_url="https://stw.icmr.org.in/dengue.pdf",
        specialty="Infectious Diseases",
        page_number=1,
        section_title="Management",
        passage_text=(
            "Dengue fever presents with headache. Patient has no cough. "
            "Avoid aspirin in dengue fever. Administer paracetamol for fever."
        ),
        extraction_timestamp="2026-01-01T00:00:00Z",
        doc_version="1.0",
        doc_sha256="abc",
    )
    doc = ExtractedDocument(
        doc_id="doc_neg",
        title="Dengue Fever",
        specialty="Infectious Diseases",
        official_url="https://stw.icmr.org.in/dengue.pdf",
        sha256="abc",
        version="1.0",
        page_count=1,
        pages=[ExtractedPage(page_id="pg_1", doc_id="doc_neg", page_number=1, text=passage.passage_text, passages=[passage])],
    )
    ner = ClinicalEntityExtractor()
    res = ner.extract_document(doc)
    rel_tuples = {(r.source_id, r.rel_type, r.target_id) for r in res.relationships}

    assert ("disease:dengue_fever", "HAS_CONTRAINDICATION", "medication:aspirin") in rel_tuples
    assert ("disease:dengue_fever", "TREATED_WITH", "medication:aspirin") not in rel_tuples
    assert ("disease:dengue_fever", "HAS_SYMPTOM", "symptom:cough") not in rel_tuples
    assert ("disease:dengue_fever", "TREATED_WITH", "medication:paracetamol") in rel_tuples


def test_corrupted_pdf_handled_gracefully(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"NOT_A_VALID_PDF_CONTENT")
    rec = DocumentRecord(
        doc_id="icmr_corrupt",
        title="Corrupt PDF",
        official_url="https://stw.icmr.org.in/corrupt.pdf",
        local_path=str(bad_pdf),
        status="downloaded",
    )
    manifest = DocumentManifest(manifest_path=tmp_path / "manifest.json")
    manifest.upsert(rec)
    extractor = PDFExtractor(manifest=manifest)
    extractor.processed_dir = tmp_path / "processed"
    extractor.processed_dir.mkdir(parents=True, exist_ok=True)
    assert extractor.extract_document(rec) is None
    assert manifest.get("icmr_corrupt").status == "corrupted"
