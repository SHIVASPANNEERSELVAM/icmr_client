"""Fix orphan ClinicalPathway edges, split dev/held-out sets, and run manual QA test set."""

import json
import os
import sqlite3
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.evaluator import EvalQuestion, split_dev_heldout_questions
from app.qa.answer_generator import ClinicalAnswerGenerator


def main() -> None:
    conn = sqlite3.connect("data/indexes/local_kg.db")
    orphans = conn.execute(
        "SELECT node_id FROM nodes n WHERE label='ClinicalPathway' AND NOT EXISTS "
        "(SELECT 1 FROM relationships r WHERE r.source_id=n.node_id OR r.target_id=n.node_id)"
    ).fetchall()
    for (pid,) in orphans:
        doc_id = pid.replace("pathway:", "", 1)
        conn.execute(
            "INSERT OR IGNORE INTO relationships (source_id, rel_type, target_id, props_json) VALUES (?, ?, ?, ?)",
            (pid, "DERIVED_FROM", doc_id, "{}"),
        )
    conn.commit()
    remaining_orphans = conn.execute(
        "SELECT COUNT(*) FROM nodes n WHERE NOT EXISTS "
        "(SELECT 1 FROM relationships r WHERE r.source_id=n.node_id OR r.target_id=n.node_id)"
    ).fetchone()[0]
    conn.close()
    print("ORPHANS_AFTER_FIX:", remaining_orphans)

    qs = [EvalQuestion(**x) for x in json.loads(Path("../evaluation/test_questions.json").read_text(encoding="utf-8"))]
    dev, held = split_dev_heldout_questions(qs)
    print("DEV_COUNT:", len(dev), "HELDOUT_COUNT:", len(held))

    manual_qs = json.loads(Path("../evaluation/manual_qa_test_set.json").read_text(encoding="utf-8"))
    qa = ClinicalAnswerGenerator()
    manual_results = []
    for mq in manual_qs:
        ans = qa.answer(mq["question"], top_k=5)
        manual_results.append({
            "id": mq["id"],
            "category": mq["category"],
            "expected_behavior": mq["expected_behavior"],
            "abstained": ans.abstained,
            "source_guideline_title": ans.source_guideline_title,
            "page_number": ans.page_number,
            "llm_backend": ans.llm_backend,
            "population_detected": ans.population_detected,
            "claim_validation": ans.claim_validation.model_dump(),
            "direct_answer_preview": ans.direct_answer[:220],
        })
    Path("../audit/manual_qa_results.json").write_text(json.dumps(manual_results, indent=2), encoding="utf-8")
    print("MANUAL_QA_RESULTS:", json.dumps(manual_results, indent=2))


if __name__ == "__main__":
    main()
