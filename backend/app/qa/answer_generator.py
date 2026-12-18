"""Clinical Q&A answer generator with Ollama (qwen2.5:3b) and extractive fallback."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional
import httpx
from pydantic import BaseModel, Field

from app.config import settings
from app.logging_config import logger
from app.retrieval.hybrid_retriever import HybridRetriever, RetrievalResult, RetrievedEvidence

RESEARCH_DISCLAIMER = (
    "Research & Educational Evaluation Notice: This system is a research and evaluation prototype "
    "grounded in official ICMR Standard Treatment Workflows (STWs). It is NOT a medical diagnostic "
    "system and is not a replacement for professional medical judgement."
)


class ClaimValidationResult(BaseModel):
    total_claims: int = 0
    grounded_claims: int = 0
    ungrounded_claims: List[str] = Field(default_factory=list)
    claims_requiring_manual_review: List[str] = Field(default_factory=list)
    failure_reasons: List[str] = Field(default_factory=list)
    citation_metadata_valid: bool = False
    citation_content_verified: bool = False
    citation_verified: bool = False


class ClinicalAnswerResponse(BaseModel):
    question: str
    abstained: bool
    abstention_reason: Optional[str] = None
    direct_answer: str
    clinical_workflow: str
    diagnostic_investigations: str
    treatment_information: str
    follow_up_information: str
    source_guideline_title: str
    original_source_url: str
    page_number: Optional[int] = None
    relevant_section: str
    evidence_excerpts: List[RetrievedEvidence] = Field(default_factory=list)
    query_entities: List[Dict[str, str]] = Field(default_factory=list)
    population_detected: str = "unspecified"
    llm_backend: str
    claim_validation: ClaimValidationResult = Field(default_factory=ClaimValidationResult)
    disclaimer: str = RESEARCH_DISCLAIMER


_OLLAMA_CACHE: Dict[str, Any] = {"ts": 0.0, "val": None}


def check_ollama_status() -> Dict[str, Any]:
    now = time.time()
    if _OLLAMA_CACHE["val"] is not None and (now - _OLLAMA_CACHE["ts"]) < 30.0:
        return _OLLAMA_CACHE["val"]
    try:
        resp = httpx.get(f"{settings.OLLAMA_BASE_URL}/api/tags", timeout=0.6)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            res = {
                "connected": True,
                "url": settings.OLLAMA_BASE_URL,
                "configured_model": settings.OLLAMA_LLM_MODEL,
                "model_available": any(settings.OLLAMA_LLM_MODEL in m for m in models),
                "available_models": models,
            }
            _OLLAMA_CACHE["ts"] = now
            _OLLAMA_CACHE["val"] = res
            return res
    except Exception:
        pass
    res = {
        "connected": False,
        "url": settings.OLLAMA_BASE_URL,
        "configured_model": settings.OLLAMA_LLM_MODEL,
        "model_available": False,
        "available_models": [],
    }
    _OLLAMA_CACHE["ts"] = now
    _OLLAMA_CACHE["val"] = res
    return res


_NEG_POLARITY_RE = re.compile(r"\b(no|not|never|avoid|contra-?indicat\w*|do not|without|absent)\b", re.I)


def _detect_pop_tags(text: str) -> set[str]:
    low = text.lower()
    tags = set()
    if re.search(r"\b(adult|adults)\b", low):
        tags.add("adult")
    if re.search(r"\b(paediatric|pediatric|child|children|infant)\b", low):
        tags.add("paediatric")
    if re.search(r"\b(neonate|neonatal|newborn)\b", low):
        tags.add("neonatal")
    return tags


def validate_answer_claims(
    sections: Dict[str, str],
    evidences: List[RetrievedEvidence],
    source_title: str,
    page_number: Optional[int],
) -> ClaimValidationResult:
    """Verify claims against retrieved evidence (polarity, population, numbers, and cited page)."""
    if not evidences:
        return ClaimValidationResult()

    ev_corpus = " ".join(e.passage_text.lower() for e in evidences)
    ev_sentences = [
        s.strip().lower()
        for e in evidences
        for s in re.split(r"(?<=[.!?])\s+|\n+", e.passage_text)
        if len(s.strip()) > 10
    ]

    matching_cited = [
        e for e in evidences if e.doc_title == source_title and page_number is not None and e.page_number == page_number
    ]
    citation_metadata_valid = bool(source_title and page_number is not None and page_number >= 1 and matching_cited)
    cited_page_corpus = " ".join(e.passage_text.lower() for e in matching_cited)

    total = 0
    grounded = 0
    ungrounded: List[str] = []
    manual_review: List[str] = []
    reasons: List[str] = []
    direct_supported_on_cited_page = False

    for sec_name, text in sections.items():
        clean = re.sub(r"\[[^\]]+\]", " ", text)
        for sent in re.split(r"(?<=[.!?])\s+", clean):
            s = sent.strip()
            if len(s) < 25 or "not explicitly detailed" in s.lower() or "not specified" in s.lower():
                continue
            total += 1
            s_low = s.lower()
            tokens = [w for w in re.findall(r"[a-z0-9]{4,}", s_low) if w not in {"population", "focus", "icmr", "guideline"}]
            if not tokens:
                grounded += 1
                continue

            # 1. Numeric / dosage preservation
            nums = re.findall(r"\b\d+(?:\.\d+)?\b", s_low)
            if not all(n in ev_corpus for n in nums):
                ungrounded.append(s[:160])
                reasons.append("numeric_or_dosage_mismatch")
                continue

            # 2. Population consistency check
            claim_pops = _detect_pop_tags(s_low)
            ev_pops = _detect_pop_tags(ev_corpus)
            if claim_pops and ev_pops and not (claim_pops & ev_pops):
                ungrounded.append(s[:160])
                reasons.append("population_mismatch")
                continue

            # 3. Negation / contraindication polarity check against best-matching evidence sentence
            best_ev_sent = max(
                ev_sentences,
                key=lambda es: sum(1 for t in tokens if t in es),
                default="",
            )
            claim_neg = bool(_NEG_POLARITY_RE.search(s_low))
            ev_neg = bool(_NEG_POLARITY_RE.search(best_ev_sent))
            if best_ev_sent and (claim_neg != ev_neg) and sum(1 for t in tokens if t in best_ev_sent) >= 2:
                ungrounded.append(s[:160])
                reasons.append("negation_or_contraindication_reversal")
                continue

            # 4. Token overlap + manual review gate (do not auto-accept low-confidence claims)
            tok_ratio = sum(1 for t in tokens if t in ev_corpus) / len(tokens)
            if tok_ratio >= 0.65:
                grounded += 1
                if sec_name == "direct_answer" and cited_page_corpus:
                    cited_ratio = sum(1 for t in tokens if t in cited_page_corpus) / len(tokens)
                    if cited_ratio >= 0.60:
                        direct_supported_on_cited_page = True
            elif tok_ratio >= 0.40:
                manual_review.append(s[:160])
                reasons.append("requires_manual_review_partial_evidence")
            else:
                ungrounded.append(s[:160])
                reasons.append("insufficient_evidence_support")

    citation_content_verified = citation_metadata_valid and direct_supported_on_cited_page
    return ClaimValidationResult(
        total_claims=total,
        grounded_claims=grounded,
        ungrounded_claims=ungrounded,
        claims_requiring_manual_review=manual_review,
        failure_reasons=sorted(set(reasons)),
        citation_metadata_valid=citation_metadata_valid,
        citation_content_verified=citation_content_verified,
        citation_verified=citation_content_verified,
    )


def _extract_sentences_matching(evidences: List[RetrievedEvidence], keywords: tuple[str, ...], max_sents: int = 4) -> str:
    hits: List[str] = []
    for ev in evidences:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", ev.passage_text):
            s = sent.strip()
            if len(s) < 20:
                continue
            low = s.lower()
            if any(k in low for k in keywords) and s not in hits:
                hits.append(f"{s} [{ev.doc_title}, p.{ev.page_number}]")
                if len(hits) >= max_sents:
                    return " ".join(hits)
    return " ".join(hits) if hits else "Not explicitly detailed in the top retrieved ICMR excerpts."


class ClinicalAnswerGenerator:
    """Generates strictly evidence-grounded clinical answers."""

    def __init__(self, retriever: Optional[HybridRetriever] = None) -> None:
        self.retriever = retriever or HybridRetriever()

    def _build_prompt(self, question: str, retrieval: RetrievalResult) -> str:
        context_blocks = []
        for idx, ev in enumerate(retrieval.evidences, start=1):
            context_blocks.append(
                f"[Excerpt {idx}] Source: {ev.doc_title} | Specialty: {ev.specialty} | "
                f"Page: {ev.page_number} | Section: {ev.section_title} | URL: {ev.official_url}\n"
                f"{ev.passage_text}"
            )
        context_str = "\n\n".join(context_blocks)

        return (
            "You are a clinical research assistant summarizing official ICMR Standard Treatment Workflows (STWs).\n"
            "STRICT RULES:\n"
            "1. Answer ONLY using the provided ICMR Evidence Excerpts below.\n"
            "2. NEVER invent medicine dosages, drug names, or clinical recommendations not present in the excerpts.\n"
            "3. Distinguish adult, paediatric, and neonatal populations whenever mentioned.\n"
            "4. If evidence for a section (e.g., follow-up or investigations) is not in the excerpts, state: 'Not specified in retrieved ICMR excerpts.'\n"
            "5. Return valid JSON with keys: direct_answer, clinical_workflow, diagnostic_investigations, treatment_information, follow_up_information.\n\n"
            f"Question: {question}\n"
            f"Detected Patient Population: {retrieval.population_detected}\n\n"
            f"ICMR Evidence Excerpts:\n{context_str}\n\n"
            "JSON Response:"
        )

    def _call_ollama(self, prompt: str) -> Optional[Dict[str, str]]:
        status = check_ollama_status()
        if not status["connected"]:
            return None
        try:
            resp = httpx.post(
                f"{settings.OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": settings.OLLAMA_LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.1},
                },
                timeout=settings.LLM_TIMEOUT_SECONDS,
            )
            resp.raise_for_status()
            raw = resp.json().get("response", "").strip()
            parsed = json.loads(raw)
            return {
                "direct_answer": str(parsed.get("direct_answer", "")),
                "clinical_workflow": str(parsed.get("clinical_workflow", "")),
                "diagnostic_investigations": str(parsed.get("diagnostic_investigations", "")),
                "treatment_information": str(parsed.get("treatment_information", "")),
                "follow_up_information": str(parsed.get("follow_up_information", "")),
            }
        except Exception as exc:
            logger.warning("Ollama generation failed (%s), using extractive grounded fallback.", exc)
            return None

    def _extractive_fallback(self, retrieval: RetrievalResult) -> Dict[str, str]:
        evs = retrieval.evidences
        top = evs[0]
        top_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", top.passage_text) if len(s.strip()) > 20]
        direct = " ".join(top_sents[:3]) if top_sents else top.passage_text[:500]
        if retrieval.population_detected != "unspecified":
            direct = f"[Population focus: {retrieval.population_detected}] {direct}"

        workflow = _extract_sentences_matching(
            evs, ("step", "assess", "evaluate", "refer", "manage", "stabilize", "monitor", "screen", "workflow")
        )
        investigations = _extract_sentences_matching(
            evs, ("investigat", "test", "cbc", "blood", "x-ray", "ecg", "ultrasound", "culture", "biopsy", "hba1c", "creatinine", "diagnos")
        )
        treatment = _extract_sentences_matching(
            evs, ("treat", "therap", "drug", "medicat", "mg", "iv ", "oral", "antibiotic", "insulin", "oxygen", "fluid", "regimen", "dose")
        )
        follow_up = _extract_sentences_matching(
            evs, ("follow", "monitor", "review", "repeat", "discharge", "counsel", "reassess", "prevent")
        )
        return {
            "direct_answer": direct,
            "clinical_workflow": workflow,
            "diagnostic_investigations": investigations,
            "treatment_information": treatment,
            "follow_up_information": follow_up,
        }

    def answer(self, question: str, top_k: int = settings.TOP_K_RETRIEVAL) -> ClinicalAnswerResponse:
        retrieval = self.retriever.retrieve(question, top_k=top_k)

        if retrieval.abstained or not retrieval.evidences:
            return ClinicalAnswerResponse(
                question=question,
                abstained=True,
                abstention_reason=retrieval.abstention_reason or "Insufficient ICMR evidence retrieved.",
                direct_answer=(
                    "Abstained: No sufficiently relevant official ICMR Standard Treatment Workflow "
                    "evidence was retrieved to answer this question safely."
                ),
                clinical_workflow="Not available (abstained due to insufficient evidence).",
                diagnostic_investigations="Not available (abstained due to insufficient evidence).",
                treatment_information="Not available (abstained due to insufficient evidence).",
                follow_up_information="Not available (abstained due to insufficient evidence).",
                source_guideline_title="None (Abstained)",
                original_source_url="",
                page_number=None,
                relevant_section="",
                evidence_excerpts=retrieval.evidences,
                query_entities=retrieval.query_entities,
                population_detected=retrieval.population_detected,
                llm_backend="abstention_gate",
            )

        top = retrieval.evidences[0]
        prompt = self._build_prompt(question, retrieval)
        llm_out = self._call_ollama(prompt)
        if llm_out is not None:
            backend_name = f"ollama_llm:{settings.OLLAMA_LLM_MODEL}"
        else:
            llm_out = self._extractive_fallback(retrieval)
            backend_name = "extractive_grounded_fallback"

        # Detect multi-population or multi-guideline qualifications
        populations_seen = {
            p for p in (
                "neonatal" if "neonat" in ev.passage_text.lower() else
                "paediatric" if any(k in ev.passage_text.lower() for k in ("paediatric", "pediatric", "child")) else
                "adult" if "adult" in ev.passage_text.lower() else ""
                for ev in retrieval.evidences
            ) if p
        }
        if len(populations_seen) > 1 and "population" not in llm_out["direct_answer"].lower():
            llm_out["direct_answer"] = (
                f"[Note: Retrieved ICMR excerpts reference multiple populations ({', '.join(sorted(populations_seen))}); "
                f"verify age/population applicability.] {llm_out['direct_answer']}"
            )

        claim_val = validate_answer_claims(
            llm_out, retrieval.evidences, top.doc_title, top.page_number
        )

        return ClinicalAnswerResponse(
            question=question,
            abstained=False,
            direct_answer=llm_out["direct_answer"],
            clinical_workflow=llm_out["clinical_workflow"],
            diagnostic_investigations=llm_out["diagnostic_investigations"],
            treatment_information=llm_out["treatment_information"],
            follow_up_information=llm_out["follow_up_information"],
            source_guideline_title=top.doc_title,
            original_source_url=top.official_url,
            page_number=top.page_number,
            relevant_section=top.section_title,
            evidence_excerpts=retrieval.evidences,
            query_entities=retrieval.query_entities,
            population_detected=retrieval.population_detected,
            llm_backend=backend_name,
            claim_validation=claim_val,
        )
