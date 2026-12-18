"""Neo4j Knowledge Graph schema definitions, constraints, and indexes."""

from typing import List

NODE_LABELS: List[str] = [
    "GuidelineDocument",
    "ClinicalConcept",
    "Disease",
    "Symptom",
    "ClinicalSign",
    "Investigation",
    "LaboratoryTest",
    "Medication",
    "Treatment",
    "Procedure",
    "Specialty",
    "ClinicalPathway",
    "ClinicalStep",
    "Contraindication",
    "RiskFactor",
    "PatientPopulation",
    "DocumentSection",
    "DocumentPage",
    "GuidelinePassage",
]

RELATIONSHIP_TYPES: List[str] = [
    "HAS_SYMPTOM",
    "HAS_SIGN",
    "REQUIRES_INVESTIGATION",
    "HAS_DIAGNOSIS",
    "MANAGED_BY",
    "TREATED_WITH",
    "HAS_PROCEDURE",
    "BELONGS_TO_SPECIALTY",
    "HAS_CLINICAL_STEP",
    "HAS_CONTRAINDICATION",
    "APPLIES_TO",
    "HAS_SECTION",
    "HAS_PAGE",
    "HAS_PASSAGE",
    "MENTIONS",
    "DERIVED_FROM",
    "RELATED_TO",
]

REQUIRED_NODE_THRESHOLD = 14001


def get_constraint_queries() -> List[str]:
    """Generate Cypher uniqueness constraints for all 19 node labels."""
    queries = []
    for label in NODE_LABELS:
        cname = f"uniq_{label.lower()}_node_id"
        queries.append(
            f"CREATE CONSTRAINT {cname} IF NOT EXISTS FOR (n:{label}) REQUIRE n.node_id IS UNIQUE"
        )
    return queries


def get_index_queries() -> List[str]:
    """Generate Cypher property indexes for fast entity and passage lookup."""
    return [
        "CREATE INDEX idx_disease_canonical IF NOT EXISTS FOR (n:Disease) ON (n.canonical_name)",
        "CREATE INDEX idx_symptom_canonical IF NOT EXISTS FOR (n:Symptom) ON (n.canonical_name)",
        "CREATE INDEX idx_medication_canonical IF NOT EXISTS FOR (n:Medication) ON (n.canonical_name)",
        "CREATE INDEX idx_passage_doc_id IF NOT EXISTS FOR (n:GuidelinePassage) ON (n.doc_id)",
        "CREATE INDEX idx_document_title IF NOT EXISTS FOR (n:GuidelineDocument) ON (n.title)",
    ]
