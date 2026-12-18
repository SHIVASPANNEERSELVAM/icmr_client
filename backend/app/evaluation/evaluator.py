"""Retrieval and Q&A evaluation pipeline grounded in actual ingested ICMR documents."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.config import PROJECT_ROOT, settings
from app.ingestion.manifest import DocumentManifest
from app.ingestion.pdf_extractor import ExtractedDocument
from app.qa.answer_generator import ClinicalAnswerGenerator
from app.retrieval.hybrid_retriever import HybridRetriever


class EvalQuestion(BaseModel):
    id: str
    category: str
    question: str
    expected_doc_ids: List[str] = Field(default_factory=list)
    expected_doc_title_keywords: List[str] = Field(default_factory=list)
    should_abstain: bool = False


def compute_retrieval_metrics(rel_flags: List[bool], total_relevant: int = 1) -> Dict[str, float]:
    """Compute document-level Precision@K, Recall@K, Hit@K, and Reciprocal Rank."""
    if not rel_flags:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "hit_at_k": 0.0, "rr": 0.0}
    hit = 1.0 if any(rel_flags) else 0.0
    prec = sum(1 for f in rel_flags if f) / len(rel_flags)
    # Document-level recall: 1.0 if the gold document appears in top-K (for single-gold-doc queries)
    rec = hit if total_relevant <= 1 else min(1.0, sum(1 for f in rel_flags if f) / total_relevant)
    rr = 0.0
    for rank, flag in enumerate(rel_flags, start=1):
        if flag:
            rr = 1.0 / rank
            break
    return {"precision_at_k": prec, "recall_at_k": rec, "hit_at_k": hit, "rr": rr}


def split_dev_heldout_questions(
    questions: List[EvalQuestion],
    output_dir: Optional[Path] = None,
) -> tuple[List[EvalQuestion], List[EvalQuestion]]:
    """Deterministically split questions into separate development and held-out sets."""
    dev = [q for i, q in enumerate(questions) if i % 2 == 0]
    heldout = [q for i, q in enumerate(questions) if i % 2 == 1]
    base_dir = output_dir or (PROJECT_ROOT / "evaluation")
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "dev_questions.json").write_text(json.dumps([q.model_dump() for q in dev], indent=2), encoding="utf-8")
    (base_dir / "heldout_questions.json").write_text(json.dumps([q.model_dump() for q in heldout], indent=2), encoding="utf-8")
    return dev, heldout


def build_verified_eval_dataset(output_path: Optional[Path] = None) -> List[EvalQuestion]:
    """Build >=30 evaluation questions strictly from actually ingested ICMR documents."""
    manifest = DocumentManifest()
    processed = [d for d in manifest.list_all() if d.status == "processed"]

    questions: List[EvalQuestion] = []
    idx = 0

    category_templates = [
        ("Cardiology", ["hypertension", "chest pain", "myocardial", "heart failure", "cardiac", "acs", "stemi", "arrhythmia"]),
        ("Neurology", ["stroke", "epilepsy", "seizure", "headache", "meningitis", "neurolog"]),
        ("Oncology", ["cancer", "carcinoma", "oncology", "breast", "cervical", "oral", "tumor", "leukemia"]),
        ("Infectious Diseases", ["tuberculosis", "dengue", "malaria", "typhoid", "sepsis", "hepatitis", "hiv", "fever", "infection"]),
        ("Respiratory Medicine", ["asthma", "copd", "pneumonia", "respiratory", "bronch", "pleural"]),
        ("Paediatrics", ["paediatric", "pediatric", "child", "neonat", "infant", "diarrhea"]),
        ("Emergency Medicine", ["emergency", "poison", "snake", "anaphylaxis", "shock", "trauma", "burn", "resuscitation"]),
        ("Endocrinology", ["diabetes", "thyroid", "endocrin", "pcos", "insulin", "ketoacidosis"]),
        ("Obstetrics and Gynaecology", ["pregnan", "preeclampsia", "eclampsia", "postpartum", "obstetric", "gynaec", "maternal"]),
    ]

    used_docs: set[str] = set()
    for cat, kws in category_templates:
        matched_docs = [
            d for d in processed
            if any(kw in f"{d.title} {d.specialty}".lower() for kw in kws)
        ]
        for d in matched_docs[:4]:
            idx += 1
            used_docs.add(d.doc_id)
            questions.append(
                EvalQuestion(
                    id=f"eval_{idx:02d}",
                    category=cat,
                    question=f"What are the ICMR Standard Treatment Workflow diagnostic investigations and management recommendations for {d.title}?",
                    expected_doc_ids=[d.doc_id],
                    expected_doc_title_keywords=[w for w in d.title.lower().split() if len(w) > 3][:3],
                    should_abstain=False,
                )
            )

    # Fill up to at least 28 answerable questions from remaining processed docs
    for d in processed:
        if len(questions) >= 28:
            break
        if d.doc_id in used_docs:
            continue
        idx += 1
        used_docs.add(d.doc_id)
        questions.append(
            EvalQuestion(
                id=f"eval_{idx:02d}",
                category=d.specialty or "General Medicine",
                question=f"Summarize the clinical workflow, investigations, and treatment in the ICMR guideline for {d.title}.",
                expected_doc_ids=[d.doc_id],
                expected_doc_title_keywords=[w for w in d.title.lower().split() if len(w) > 3][:3],
                should_abstain=False,
            )
        )

    # Add 4 out-of-scope / abstention test questions
    abstention_queries = [
        ("Abstention", "What is the ICMR clinical protocol for spaceflight radiation sickness on Mars?"),
        ("Abstention", "What is the recommended chemotherapy dosage for canine parvovirus?"),
        ("Abstention", "How do I configure Kubernetes ingress for a hospital EHR cluster?"),
        ("Abstention", "What is the ICMR STW dosage for alien xenobiotic exposure?"),
    ]
    for cat, q_text in abstention_queries:
        idx += 1
        questions.append(
            EvalQuestion(
                id=f"eval_{idx:02d}",
                category=cat,
                question=q_text,
                expected_doc_ids=[],
                expected_doc_title_keywords=[],
                should_abstain=True,
            )
        )

    out = output_path or (PROJECT_ROOT / "evaluation" / "test_questions.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([q.model_dump() for q in questions], indent=2), encoding="utf-8")
    return questions


def run_evaluation(
    questions: Optional[List[EvalQuestion]] = None,
    qa_generator: Optional[ClinicalAnswerGenerator] = None,
) -> Dict[str, Any]:
    """Run independent retrieval & groundedness evaluation and write evaluation_report.md."""
    eval_file = PROJECT_ROOT / "evaluation" / "test_questions.json"
    if questions is None:
        if eval_file.exists():
            raw = json.loads(eval_file.read_text(encoding="utf-8"))
            questions = [EvalQuestion(**item) for item in raw]
        else:
            questions = build_verified_eval_dataset(eval_file)

    qa = qa_generator or ClinicalAnswerGenerator()
    retriever = qa.retriever

    answerable_count = 0
    abstention_test_count = 0
    hits_at_5 = 0
    precision_sum = 0.0
    recall_sum = 0.0
    mrr_sum = 0.0
    citation_covered = 0
    correct_doc_top1 = 0
    abstained_total = 0
    abstention_correct = 0
    unsupported_claims_total = 0
    failures: List[Dict[str, Any]] = []
    per_question_results: List[Dict[str, Any]] = []

    for q in questions:
        ret = retriever.retrieve(q.question, top_k=5)
        ans = qa.answer(q.question, top_k=5)

        if ans.abstained:
            abstained_total += 1

        if q.should_abstain:
            abstention_test_count += 1
            if ans.abstained:
                abstention_correct += 1
            else:
                failures.append({"id": q.id, "question": q.question, "reason": "Failed to abstain on out-of-scope query"})
            per_question_results.append({
                "id": q.id,
                "category": q.category,
                "should_abstain": True,
                "abstained": ans.abstained,
                "hit_at_5": None,
                "mrr": None,
            })
            continue

        answerable_count += 1
        retrieved_doc_ids = [ev.doc_id for ev in ret.evidences]

        def is_relevant(ev) -> bool:
            if ev.doc_id in q.expected_doc_ids:
                return True
            t_low = ev.doc_title.lower()
            return bool(q.expected_doc_title_keywords) and all(k in t_low for k in q.expected_doc_title_keywords)

        rel_flags = [is_relevant(ev) for ev in ret.evidences]
        hit = any(rel_flags)
        if hit:
            hits_at_5 += 1
        else:
            failures.append({
                "id": q.id,
                "category": q.category,
                "question": q.question,
                "expected_doc_ids": q.expected_doc_ids,
                "retrieved_titles": [ev.doc_title for ev in ret.evidences],
            })

        if rel_flags and rel_flags[0]:
            correct_doc_top1 += 1

        prec_5 = (sum(1 for f in rel_flags if f) / len(rel_flags)) if rel_flags else 0.0
        rec_5 = 1.0 if hit else 0.0
        rr = 0.0
        for rank, flag in enumerate(rel_flags, start=1):
            if flag:
                rr = 1.0 / rank
                break

        precision_sum += prec_5
        recall_sum += rec_5
        mrr_sum += rr

        if not ans.abstained and ans.source_guideline_title and ans.page_number is not None and ans.evidence_excerpts:
            citation_covered += 1

        # Groundedness check: if not abstained, verify direct_answer shares tokens with retrieved passages
        if not ans.abstained and ret.evidences:
            ev_text = " ".join(e.passage_text.lower() for e in ret.evidences)
            ans_words = {w for w in ans.direct_answer.lower().split() if len(w) > 5}
            if ans_words:
                overlap_ratio = sum(1 for w in ans_words if w in ev_text) / len(ans_words)
                if overlap_ratio < 0.35:
                    unsupported_claims_total += 1

        per_question_results.append({
            "id": q.id,
            "category": q.category,
            "should_abstain": False,
            "abstained": ans.abstained,
            "hit_at_5": hit,
            "precision_at_5": round(prec_5, 4),
            "mrr": round(rr, 4),
            "top_source": ans.source_guideline_title,
        })

    n_ans = max(1, answerable_count)
    n_tot = max(1, len(questions))
    n_abs = max(1, abstention_test_count)

    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(questions),
        "answerable_questions": answerable_count,
        "abstention_test_questions": abstention_test_count,
        "precision_at_5": round(precision_sum / n_ans, 4),
        "recall_at_5": round(recall_sum / n_ans, 4),
        "hit_at_5": round(hits_at_5 / n_ans, 4),
        "mrr": round(mrr_sum / n_ans, 4),
        "citation_coverage": round(citation_covered / n_ans, 4),
        "correct_document_retrieval_top1": round(correct_doc_top1 / n_ans, 4),
        "unsupported_claim_rate": round(unsupported_claims_total / n_ans, 4),
        "abstention_rate": round(abstained_total / n_tot, 4),
        "abstention_correctness": round(abstention_correct / n_abs, 4),
        "retrieval_failures": failures,
        "results": per_question_results,
    }

    (settings.PROCESSED_DIR / "evaluation_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _write_markdown_report(summary)
    return summary


def _write_markdown_report(summary: Dict[str, Any]) -> None:
    report_path = PROJECT_ROOT / "evaluation" / "evaluation_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# ICMR Clinical Knowledge Graph QA — Retrieval & Evaluation Report",
        "",
        f"**Evaluated At:** {summary['evaluated_at']}",
        f"**Total Questions:** {summary['total_questions']} "
        f"({summary['answerable_questions']} ICMR-grounded, {summary['abstention_test_questions']} out-of-scope abstention tests)",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Hit@5 | {summary['hit_at_5']:.4f} |",
        f"| Precision@5 | {summary['precision_at_5']:.4f} |",
        f"| Recall@5 | {summary['recall_at_5']:.4f} |",
        f"| Mean Reciprocal Rank (MRR) | {summary['mrr']:.4f} |",
        f"| Correct Document Retrieval (Top-1) | {summary['correct_document_retrieval_top1']:.4f} |",
        f"| Citation Coverage | {summary['citation_coverage']:.4f} |",
        f"| Unsupported Claim Rate | {summary['unsupported_claim_rate']:.4f} |",
        f"| Abstention Rate (Overall) | {summary['abstention_rate']:.4f} |",
        f"| Abstention Correctness | {summary['abstention_correctness']:.4f} |",
        "",
        "## Retrieval Failures",
        "",
    ]
    if not summary["retrieval_failures"]:
        lines.append("No retrieval or abstention failures recorded.")
    else:
        for f in summary["retrieval_failures"]:
            lines.append(f"- **{f['id']}**: {f['question']} — {f.get('reason', 'Expected doc not in top-5')}")

    report_path.write_text("\n".join(lines), encoding="utf-8")
