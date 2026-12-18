"""Expanded validation tests for metrics, clinical NLP edge cases, QA factuality, and graph parity."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.evaluator import EvalQuestion, compute_retrieval_metrics, split_dev_heldout_questions
from app.extraction.entity_extractor import ClinicalEntityExtractor
from app.graph.local_graph_store import LocalGraphStore
from app.graph.neo4j_store import Neo4jGraphStore
from app.graph.schema import NODE_LABELS, RELATIONSHIP_TYPES, get_constraint_queries, get_index_queries
from app.ingestion.pdf_extractor import ExtractedDocument, ExtractedPage, ExtractedPassage
from app.qa.answer_generator import validate_answer_claims
from app.retrieval.hybrid_retriever import RetrievedEvidence


def test_retrieval_metric_calculations() -> None:
    # Single gold doc appearing twice in 5 results (max 2 per doc_id cap -> 0.40 max precision)
    m = compute_retrieval_metrics([True, False, True, False, False], total_relevant=1)
    assert m["precision_at_k"] == 0.4
    assert m["recall_at_k"] == 1.0
    assert m["hit_at_k"] == 1.0
    assert m["rr"] == 1.0

    # Gold doc at rank 3
    m2 = compute_retrieval_metrics([False, False, True, False, False], total_relevant=1)
    assert m2["precision_at_k"] == 0.2
    assert m2["rr"] == 1.0 / 3.0

    # No relevant doc
    m3 = compute_retrieval_metrics([False, False, False, False, False], total_relevant=1)
    assert m3["hit_at_k"] == 0.0
    assert m3["rr"] == 0.0


def test_dev_heldout_split(tmp_path: Path) -> None:
    qs = [EvalQuestion(id=f"q_{i}", category="Cardiology", question=f"Question {i}?") for i in range(10)]
    dev, heldout = split_dev_heldout_questions(qs, output_dir=tmp_path)
    assert len(dev) == 5
    assert len(heldout) == 5
    assert {q.id for q in dev}.isdisjoint({q.id for q in heldout})


def test_nlp_negation_before_after_and_population_and_multi_entity() -> None:
    text = (
        "Hypertension and diabetes mellitus in pregnant women require careful monitoring. "
        "Headache is absent and there is no chest pain. "
        "Enalapril is contraindicated in pregnancy; avoid enalapril and initiate nifedipine or amlodipine."
    )
    passage = ExtractedPassage(
        passage_id="p_edge_1",
        doc_id="doc_edge",
        doc_title="Gestational Hypertension",
        official_url="https://stw.icmr.org.in/htn.pdf",
        specialty="Obstetrics and Gynaecology",
        page_number=2,
        section_title="Management Table",
        passage_text=text,
        extraction_timestamp="2026-01-01T00:00:00Z",
        doc_version="1.0",
        doc_sha256="xyz",
    )
    doc = ExtractedDocument(
        doc_id="doc_edge",
        title="Gestational Hypertension",
        specialty="Obstetrics and Gynaecology",
        official_url="https://stw.icmr.org.in/htn.pdf",
        sha256="xyz",
        version="1.0",
        page_count=1,
        pages=[ExtractedPage(page_id="pg_edge", doc_id="doc_edge", page_number=2, text=text, passages=[passage])],
    )
    ner = ClinicalEntityExtractor()
    res = ner.extract_document(doc)
    rels = {(r.source_id, r.rel_type, r.target_id) for r in res.relationships}

    # Post-entity negation ("Headache is absent") and pre-entity negation ("no chest pain")
    assert ("disease:gestational_hypertension", "HAS_SYMPTOM", "symptom:headache") not in rels
    assert ("disease:gestational_hypertension", "HAS_SYMPTOM", "symptom:chest_pain") not in rels
    # Contraindication vs treatment
    assert ("disease:gestational_hypertension", "HAS_CONTRAINDICATION", "medication:enalapril") in rels
    assert ("disease:gestational_hypertension", "TREATED_WITH", "medication:enalapril") not in rels
    assert ("disease:gestational_hypertension", "TREATED_WITH", "medication:nifedipine") in rels
    assert ("disease:gestational_hypertension", "TREATED_WITH", "medication:amlodipine") in rels
    # Population association
    assert ("disease:hypertension", "APPLIES_TO", "patientpopulation:pregnant_women") in rels


def test_claim_level_evidence_validation() -> None:
    ev = RetrievedEvidence(
        passage_id="p1",
        doc_id="d1",
        doc_title="Essential Hypertension",
        official_url="https://stw.icmr.org.in/htn.pdf",
        specialty="Cardiology",
        page_number=1,
        section_title="Treatment",
        passage_text="Initiate amlodipine 5 mg once daily for essential hypertension in adults.",
        hybrid_score=0.85,
    )
    good = validate_answer_claims(
        {"direct_answer": "Initiate amlodipine 5 mg once daily for essential hypertension in adults."},
        [ev],
        "Essential Hypertension",
        1,
    )
    assert good.citation_verified is True
    assert good.grounded_claims == 1
    assert good.ungrounded_claims == []

    fabricated = validate_answer_claims(
        {"treatment_information": "Administer intravenous doxorubicin 500 mg immediately for hypertension."},
        [ev],
        "Essential Hypertension",
        1,
    )
    assert len(fabricated.ungrounded_claims) == 1


def test_sqlite_and_neo4j_schema_parity(tmp_path: Path) -> None:
    assert len(NODE_LABELS) == 19
    assert len(RELATIONSHIP_TYPES) == 17
    assert len(get_constraint_queries()) == 19
    assert len(get_index_queries()) >= 5

    store = LocalGraphStore(db_path=tmp_path / "parity.db")
    store.upsert_nodes_batch("Disease", [{"node_id": "disease:asthma", "name": "Asthma", "canonical_name": "asthma"}])
    store.upsert_nodes_batch("Disease", [{"node_id": "disease:asthma", "name": "Asthma", "canonical_name": "asthma"}])
    assert store.get_statistics()["total_nodes"] == 1

    neo = Neo4jGraphStore()
    # Neo4j is not running on this host; verify graceful False instead of crash
    assert neo.is_connected() is False
