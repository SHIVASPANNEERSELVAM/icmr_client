"""Unit tests for strengthened claim validation, citation verification, and bullet reconstruction."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.extraction.entity_extractor import classify_clinical_step, reconstruct_bullet_steps
from app.qa.answer_generator import validate_answer_claims
from app.retrieval.hybrid_retriever import RetrievedEvidence


def _ev(
    doc_title: str = "Essential Hypertension",
    page_number: int = 1,
    text: str = "Initiate amlodipine 5 mg once daily in adults. Avoid atenolol in asthma.",
    doc_id: str = "doc1",
) -> RetrievedEvidence:
    return RetrievedEvidence(
        passage_id=f"{doc_id}_p{page_number}",
        doc_id=doc_id,
        doc_title=doc_title,
        official_url="https://stw.icmr.org.in/test.pdf",
        specialty="Cardiology",
        page_number=page_number,
        section_title="Management",
        passage_text=text,
        hybrid_score=0.85,
    )


def test_claim_negation_reversal_and_contradiction() -> None:
    ev = _ev(text="Avoid aspirin in dengue fever due to bleeding risk. Administer paracetamol for fever.")
    res = validate_answer_claims(
        {"treatment_information": "Administer aspirin in dengue fever for bleeding control."},
        [ev],
        "Essential Hypertension",
        1,
    )
    assert len(res.ungrounded_claims) == 1
    assert "negation_or_contraindication_reversal" in res.failure_reasons


def test_claim_adult_vs_paediatric_mismatch() -> None:
    ev = _ev(
        doc_title="Paediatrics Severe Pneumonia",
        text="Administer amoxicillin dispersible tablets in children aged 2 to 59 months.",
    )
    res = validate_answer_claims(
        {"treatment_information": "Administer amoxicillin dispersible tablets in adults for severe pneumonia."},
        [ev],
        "Paediatrics Severe Pneumonia",
        1,
    )
    assert len(res.ungrounded_claims) == 1
    assert "population_mismatch" in res.failure_reasons


def test_claim_dosage_change_detected() -> None:
    ev = _ev(text="Initiate amlodipine 5 mg once daily for hypertension in adults.")
    res = validate_answer_claims(
        {"treatment_information": "Initiate amlodipine 50 mg once daily for hypertension in adults."},
        [ev],
        "Essential Hypertension",
        1,
    )
    assert len(res.ungrounded_claims) == 1
    assert "numeric_or_dosage_mismatch" in res.failure_reasons


def test_claim_partial_evidence_marked_for_manual_review() -> None:
    ev = _ev(text="Monitor blood pressure every four weeks and check serum creatinine.")
    res = validate_answer_claims(
        {"follow_up_information": "Monitor blood pressure every four weeks and schedule annual retinal angiography."},
        [ev],
        "Essential Hypertension",
        1,
    )
    assert len(res.claims_requiring_manual_review) == 1
    assert "requires_manual_review_partial_evidence" in res.failure_reasons


def test_citation_verification_distinguishes_metadata_and_content() -> None:
    ev1 = _ev(
        doc_title="Essential Hypertension",
        page_number=1,
        text="Lifestyle modification and salt restriction are recommended for essential hypertension.",
        doc_id="d1",
    )
    ev2 = _ev(
        doc_title="Diabetic Ketoacidosis",
        page_number=2,
        text="Administer intravenous regular insulin and normal saline for diabetic ketoacidosis.",
        doc_id="d2",
    )

    # 1. Wrong document title -> metadata invalid
    r_wrong_title = validate_answer_claims(
        {"direct_answer": "Lifestyle modification and salt restriction are recommended for essential hypertension."},
        [ev1],
        "Wrong Guideline Title",
        1,
    )
    assert r_wrong_title.citation_metadata_valid is False
    assert r_wrong_title.citation_content_verified is False

    # 2. Wrong page number -> metadata invalid
    r_wrong_page = validate_answer_claims(
        {"direct_answer": "Lifestyle modification and salt restriction are recommended for essential hypertension."},
        [ev1],
        "Essential Hypertension",
        99,
    )
    assert r_wrong_page.citation_metadata_valid is False
    assert r_wrong_page.citation_content_verified is False

    # 3. Correct metadata (ev1 p.1) but direct_answer only supported by ev2 -> metadata valid, content NOT verified
    r_irrelevant_page = validate_answer_claims(
        {"direct_answer": "Administer intravenous regular insulin and normal saline for diabetic ketoacidosis."},
        [ev1, ev2],
        "Essential Hypertension",
        1,
    )
    assert r_irrelevant_page.citation_metadata_valid is True
    assert r_irrelevant_page.citation_content_verified is False

    # 4. Missing source excerpt -> both False
    r_missing = validate_answer_claims(
        {"direct_answer": "Administer intravenous regular insulin."},
        [],
        "Diabetic Ketoacidosis",
        2,
    )
    assert r_missing.citation_metadata_valid is False
    assert r_missing.citation_content_verified is False


def test_bullet_reconstruction_and_step_classification() -> None:
    raw_text = (
        "1. Assess airway, breathing and\n"
        "circulation immediately in emergency care.\n"
        "• Review by Editorial Board\n"
        "2. Short frag\n"
        "3. Serum potassium and creatinine baseline panel.\n"
    )
    steps = reconstruct_bullet_steps(raw_text)
    assert any("Assess airway, breathing and circulation immediately" in s for s in steps)
    assert classify_clinical_step("Assess airway, breathing and circulation immediately in emergency care.") == "valid_actionable"
    assert classify_clinical_step("Review by Editorial Board") == "non_actionable"
    assert classify_clinical_step("Short frag") == "incomplete_fragment"
    assert classify_clinical_step("Serum potassium and creatinine baseline panel.") == "uncertain"
