"""Structured clinical entity and relationship extraction using spaCy PhraseMatcher + rules."""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Optional, Set, Tuple

import spacy
from pydantic import BaseModel, Field
from spacy.matcher import PhraseMatcher

from app.extraction.medical_dictionaries import CLINICAL_ENTITY_DICTIONARY
from app.ingestion.pdf_extractor import ExtractedDocument, ExtractedPassage
from app.logging_config import logger


class ExtractedEntity(BaseModel):
    node_id: str
    label: str  # Neo4j node label e.g. Disease, Symptom, Medication
    name: str
    canonical_name: str
    doc_id: str
    passage_id: str
    page_number: int
    section_title: str


class ExtractedRelationship(BaseModel):
    source_id: str
    source_label: str
    rel_type: str
    target_id: str
    target_label: str
    doc_id: str
    passage_id: str
    page_number: int
    evidence_text: str = ""


class ClinicalStepItem(BaseModel):
    step_id: str
    pathway_id: str
    step_number: int
    description: str
    quality_class: str = "uncertain"  # valid_actionable, incomplete_fragment, non_actionable, uncertain
    normalized_text: str = ""
    doc_id: str
    passage_id: str
    page_number: int


class DocumentExtractionResult(BaseModel):
    doc_id: str
    entities: List[ExtractedEntity] = Field(default_factory=list)
    relationships: List[ExtractedRelationship] = Field(default_factory=list)
    clinical_steps: List[ClinicalStepItem] = Field(default_factory=list)
    pathway_id: str = ""
    pathway_name: str = ""


ACTION_VERBS_RE = re.compile(
    r"\b(assess|check|evaluate|examine|measure|monitor|obtain|perform|order|send|screen|suspect|"
    r"diagnose|confirm|rule out|initiate|start|administer|give|prescribe|treat|manage|refer|"
    r"admit|stabilize|resuscitate|infuse|avoid|discontinue|stop|continue|counsel|advise|follow[- ]up|"
    r"repeat|review|ensure|maintain|correct|replace|supplement|ventilate|intubate)\b",
    re.I,
)
NON_ACTIONABLE_RE = re.compile(
    r"\b(editorial board|advisory|public comments|global burden|prevalence studies|hbp of ab-pmjay|"
    r"copyright|acknowledg|table of contents|abbreviations|published by|icmr headquarters)\b",
    re.I,
)


def classify_clinical_step(desc: str) -> str:
    """Classify a clinical step without deleting uncertain clinical content."""
    d = re.sub(r"\s+", " ", (desc or "")).strip()
    if NON_ACTIONABLE_RE.search(d):
        return "non_actionable"
    if len(d) < 25 or (d and d[-1] not in ".!?:)" and len(d.split()) <= 5 and not ACTION_VERBS_RE.search(d)):
        return "incomplete_fragment"
    if ACTION_VERBS_RE.search(d):
        return "valid_actionable"
    return "uncertain"


def reconstruct_bullet_steps(text: str) -> List[str]:
    """Reconstruct multi-line wrapped bullets into complete clinical step sentences."""
    bullet_start = re.compile(r"^\s*(?:step\s*\d+|(?:\d+|[a-zA-Z])[.)]|[-•▪])\s+(.+)$", re.I)
    heading_like = re.compile(r"^[A-Z0-9\s:/()-]{4,60}$")
    lines = text.splitlines()
    steps: List[str] = []
    current = ""

    for raw in lines:
        s = raw.strip()
        if not s:
            if current:
                steps.append(current.strip())
                current = ""
            continue
        m = bullet_start.match(raw)
        if m:
            if current:
                steps.append(current.strip())
            current = m.group(1).strip()
        elif current:
            # Join wrapped continuation lines unless it looks like a new uppercase section heading
            if heading_like.match(s) and s.isupper():
                steps.append(current.strip())
                current = ""
            else:
                if current.endswith("-"):
                    current = current[:-1] + s
                else:
                    current = f"{current} {s}"
                if current.endswith((".", "!", "?")):
                    steps.append(current.strip())
                    current = ""
    if current:
        steps.append(current.strip())
    return steps


def normalize_entity_name(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    aliases = {
        "paediatric": "pediatric",
        "paediatrics": "pediatric",
        "pediatrics": "pediatric",
        "children": "child",
        "adults": "adult",
        "infants": "infant",
        "neonates": "neonate",
        "ecg": "electrocardiogram",
        "cbc": "complete blood count",
        "lft": "liver function test",
        "abg": "arterial blood gas",
        "usg": "ultrasound",
        "ors": "oral rehydration salts",
        "iv fluids": "intravenous fluids",
        "copd": "chronic obstructive pulmonary disease",
        "tsh": "thyroid stimulating hormone",
        "pci": "percutaneous coronary intervention",
        "cabg": "coronary artery bypass grafting",
        "cpr": "cardiopulmonary resuscitation",
        "att": "antitubercular therapy",
    }
    return aliases.get(cleaned, cleaned)


def make_entity_id(label: str, canonical_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", canonical_name.lower()).strip("_")
    return f"{label.lower()}:{slug}"


class ClinicalEntityExtractor:
    """Extracts clinical entities, pathways, steps, and grounded relationships."""

    def __init__(self) -> None:
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except Exception:
            self.nlp = spacy.blank("en")

        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        for label, terms in CLINICAL_ENTITY_DICTIONARY.items():
            patterns = [self.nlp.make_doc(term) for term in terms]
            self.matcher.add(label, patterns)

        # Extract ClinicalSteps from meaningful numbered/bulleted clinical workflow lines
        self._step_pattern = re.compile(r"^\s*(?:step\s*\d+|(?:\d+|[a-zA-Z])[.)]|[-•▪])\s+(.{25,260})$", re.IGNORECASE)
        self._step_boilerplate = re.compile(
            r"\b(editorial board|advisory|public comments|global burden|prevalence studies|hbp of ab-pmjay|copyright|acknowledg|table of contents|abbreviations)\b",
            re.I,
        )
        self._diag_cues = re.compile(r"\b(diagnos|criteria|confirm|suspect|present(?:s|ing)? with|clinical feature)\b", re.I)
        self._negation_cues = re.compile(r"\b(no|not|without|absent|rule out|avoid|do not|never|contra-?indicated)\b", re.I)
        self._contra_cues = re.compile(r"\b(contra-?indicat|avoid|do not (?:use|give|administer))\b", re.I)

    def extract_passage_entities(self, passage: ExtractedPassage) -> List[ExtractedEntity]:
        doc = self.nlp(passage.passage_text)
        matches = self.matcher(doc)
        seen: Set[str] = set()
        results: List[ExtractedEntity] = []

        for match_id, start, end in matches:
            label = self.nlp.vocab.strings[match_id]
            span_text = doc[start:end].text.strip()
            canonical = normalize_entity_name(span_text)
            node_id = make_entity_id(label, canonical)
            if node_id in seen:
                continue
            seen.add(node_id)
            results.append(
                ExtractedEntity(
                    node_id=node_id,
                    label=label,
                    name=canonical.title(),
                    canonical_name=canonical,
                    doc_id=passage.doc_id,
                    passage_id=passage.passage_id,
                    page_number=passage.page_number,
                    section_title=passage.section_title,
                )
            )

        # Extract additional ClinicalConcept terms from capitalized multi-word clinical phrases
        # or title-matched concepts when few dictionary matches exist
        for m in re.finditer(r"\b([A-Z][a-z]{3,}(?:\s+[a-z]{3,}){1,2})\b", passage.passage_text):
            phrase = m.group(1).strip()
            low = phrase.lower()
            if any(k in low for k in ("syndrome", "disease", "disorder", "therapy", "protocol", "stage", "grade", "score", "index", "test", "care")):
                canonical = normalize_entity_name(low)
                node_id = make_entity_id("ClinicalConcept", canonical)
                if node_id not in seen:
                    seen.add(node_id)
                    results.append(
                        ExtractedEntity(
                            node_id=node_id,
                            label="ClinicalConcept",
                            name=phrase,
                            canonical_name=canonical,
                            doc_id=passage.doc_id,
                            passage_id=passage.passage_id,
                            page_number=passage.page_number,
                            section_title=passage.section_title,
                        )
                    )

        return results

    def extract_document(self, extracted_doc: ExtractedDocument) -> DocumentExtractionResult:
        all_entities: List[ExtractedEntity] = []
        all_rels: List[ExtractedRelationship] = []
        all_steps: List[ClinicalStepItem] = []

        pathway_id = f"pathway:{extracted_doc.doc_id}"
        pathway_name = f"{extracted_doc.title} Clinical Pathway"
        step_counter = 0

        # Infer primary disease(s) from document title for grounded document-level linking
        title_doc = self.nlp(extracted_doc.title)
        raw_title_diseases: List[Tuple[str, str]] = []
        for match_id, start, end in self.matcher(title_doc):
            if self.nlp.vocab.strings[match_id] == "Disease":
                canon = normalize_entity_name(title_doc[start:end].text)
                raw_title_diseases.append((make_entity_id("Disease", canon), canon))
        # Deduplicate overlapping substring matches (keep longest/most specific disease name)
        title_diseases: List[Tuple[str, str]] = []
        for did, dname in sorted(raw_title_diseases, key=lambda x: len(x[1]), reverse=True):
            if not any(dname in existing_name for _, existing_name in title_diseases):
                title_diseases.append((did, dname))

        for page in extracted_doc.pages:
            for passage in page.passages:
                p_entities = self.extract_passage_entities(passage)
                all_entities.extend(p_entities)

                # Passage MENTIONS Entity
                for ent in p_entities:
                    all_rels.append(
                        ExtractedRelationship(
                            source_id=passage.passage_id,
                            source_label="GuidelinePassage",
                            rel_type="MENTIONS",
                            target_id=ent.node_id,
                            target_label=ent.label,
                            doc_id=extracted_doc.doc_id,
                            passage_id=passage.passage_id,
                            page_number=page.page_number,
                            evidence_text=passage.passage_text[:180],
                        )
                    )

                # Sentence-level relationship extraction with negation & contraindication awareness
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", passage.passage_text) if len(s.strip()) > 10]
                for sent in sentences:
                    s_doc = self.nlp(sent)
                    s_matches = self.matcher(s_doc)
                    s_by_label: Dict[str, List[ExtractedEntity]] = {}
                    s_negated: Set[str] = set()
                    s_contraindicated: Set[str] = set()

                    for match_id, start, end in s_matches:
                        lbl = self.nlp.vocab.strings[match_id]
                        canon = normalize_entity_name(s_doc[start:end].text.strip())
                        nid = make_entity_id(lbl, canon)
                        char_start = s_doc[start].idx
                        char_end = s_doc[end - 1].idx + len(s_doc[end - 1].text)
                        raw_prefix = sent[max(0, char_start - 45) : char_start]
                        # Restrict negation/contraindication scope to the current clause
                        clause_parts = re.split(r"(?:;|,|\b(?:and|but|initiate|start|give|use|administer)\b)", raw_prefix, flags=re.I)
                        prefix_window = clause_parts[-1]
                        suffix_window = sent[char_end : min(len(sent), char_end + 25)]
                        if self._contra_cues.search(prefix_window) or self._contra_cues.search(suffix_window):
                            s_contraindicated.add(nid)
                        elif self._negation_cues.search(prefix_window) or re.search(r"\b(absent|ruled out|negative)\b", suffix_window, re.I):
                            s_negated.add(nid)

                        ent_obj = ExtractedEntity(
                            node_id=nid,
                            label=lbl,
                            name=canon.title(),
                            canonical_name=canon,
                            doc_id=extracted_doc.doc_id,
                            passage_id=passage.passage_id,
                            page_number=page.page_number,
                            section_title=passage.section_title,
                        )
                        s_by_label.setdefault(lbl, []).append(ent_obj)

                    s_diseases = s_by_label.get("Disease", [])
                    if not s_diseases and len(title_diseases) == 1:
                        did, dname = title_diseases[0]
                        s_diseases = [
                            ExtractedEntity(
                                node_id=did,
                                label="Disease",
                                name=dname.title(),
                                canonical_name=dname,
                                doc_id=extracted_doc.doc_id,
                                passage_id=passage.passage_id,
                                page_number=page.page_number,
                                section_title=passage.section_title,
                            )
                        ]

                    if self._diag_cues.search(sent):
                        for d in s_diseases:
                            all_rels.append(
                                ExtractedRelationship(
                                    source_id=passage.passage_id,
                                    source_label="GuidelinePassage",
                                    rel_type="HAS_DIAGNOSIS",
                                    target_id=d.node_id,
                                    target_label="Disease",
                                    doc_id=extracted_doc.doc_id,
                                    passage_id=passage.passage_id,
                                    page_number=page.page_number,
                                    evidence_text=sent[:180],
                                )
                            )

                    rel_mapping = [
                        ("Symptom", "HAS_SYMPTOM"),
                        ("ClinicalSign", "HAS_SIGN"),
                        ("Investigation", "REQUIRES_INVESTIGATION"),
                        ("LaboratoryTest", "REQUIRES_INVESTIGATION"),
                        ("Medication", "TREATED_WITH"),
                        ("Treatment", "TREATED_WITH"),
                        ("Procedure", "HAS_PROCEDURE"),
                        ("Contraindication", "HAS_CONTRAINDICATION"),
                        ("PatientPopulation", "APPLIES_TO"),
                        ("RiskFactor", "RELATED_TO"),
                    ]

                    for d in s_diseases:
                        all_rels.append(
                            ExtractedRelationship(
                                source_id=d.node_id,
                                source_label="Disease",
                                rel_type="MANAGED_BY",
                                target_id=pathway_id,
                                target_label="ClinicalPathway",
                                doc_id=extracted_doc.doc_id,
                                passage_id=passage.passage_id,
                                page_number=page.page_number,
                            )
                        )
                        for target_label, rel_type in rel_mapping:
                            for tgt in s_by_label.get(target_label, []):
                                actual_rel = rel_type
                                if tgt.node_id in s_contraindicated and rel_type == "TREATED_WITH":
                                    actual_rel = "HAS_CONTRAINDICATION"
                                elif tgt.node_id in s_negated and rel_type in {"HAS_SYMPTOM", "HAS_SIGN", "TREATED_WITH"}:
                                    continue
                                all_rels.append(
                                    ExtractedRelationship(
                                        source_id=d.node_id,
                                        source_label="Disease",
                                        rel_type=actual_rel,
                                        target_id=tgt.node_id,
                                        target_label=tgt.label,
                                        doc_id=extracted_doc.doc_id,
                                        passage_id=passage.passage_id,
                                        page_number=page.page_number,
                                        evidence_text=sent[:180],
                                    )
                                )

                # Reconstruct multi-line bulleted workflow steps & classify quality (never discarding uncertain clinical info)
                for desc in reconstruct_bullet_steps(passage.passage_text):
                    if len(desc) < 18 or len(desc) > 400:
                        continue
                    q_class = classify_clinical_step(desc)
                    if q_class == "non_actionable":
                        continue
                    step_counter += 1
                    norm_step = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", "", desc.lower())).strip()
                    step_hash = hashlib.sha1(f"{pathway_id}:{step_counter}:{desc[:50]}".encode()).hexdigest()[:10]
                    step_id = f"step:{extracted_doc.doc_id}_{step_counter}_{step_hash}"
                    all_steps.append(
                        ClinicalStepItem(
                            step_id=step_id,
                            pathway_id=pathway_id,
                            step_number=step_counter,
                            description=desc,
                            quality_class=q_class,
                            normalized_text=norm_step,
                            doc_id=extracted_doc.doc_id,
                            passage_id=passage.passage_id,
                            page_number=page.page_number,
                        )
                    )

        return DocumentExtractionResult(
            doc_id=extracted_doc.doc_id,
            entities=all_entities,
            relationships=all_rels,
            clinical_steps=all_steps,
            pathway_id=pathway_id,
            pathway_name=pathway_name,
        )
