"""Reassess ClinicalStep quality on 200+ random steps (seed=2026) and run dev vs held-out evaluations."""

import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.evaluator import EvalQuestion, run_evaluation
from app.extraction.entity_extractor import ClinicalEntityExtractor
from app.ingestion.manifest import DocumentManifest
from app.ingestion.pdf_extractor import PDFExtractor


def reassess_clinical_steps(sample_size: int = 220, seed: int = 2026) -> dict:
    manifest = DocumentManifest()
    processed_recs = [d for d in manifest.list_all() if d.status == "processed" and Path(d.local_path).exists()]
    random.seed(seed)
    # Sample 45 representative clinical PDFs and re-extract with layout-aware + bullet-continuation logic
    sampled_docs = random.sample(processed_recs, min(45, len(processed_recs)))

    extractor = PDFExtractor(manifest=manifest)
    extractor.processed_dir = Path("data/scratch_reassess")
    extractor.processed_dir.mkdir(parents=True, exist_ok=True)
    ner = ClinicalEntityExtractor()

    all_new_steps = []
    for rec in sampled_docs:
        ext_doc = extractor.extract_document(rec)
        if ext_doc is None:
            continue
        res = ner.extract_document(ext_doc)
        all_new_steps.extend(res.clinical_steps)

    # Restore manifest status (extract_document touches nothing harmful since rec.status is already processed)
    step_sample = random.sample(all_new_steps, min(sample_size, len(all_new_steps)))
    counts = Counter(s.quality_class for s in step_sample)
    exact_unique = len({s.description for s in all_new_steps})
    norm_unique = len({s.normalized_text for s in all_new_steps})

    examples = {}
    for cls in ("valid_actionable", "incomplete_fragment", "uncertain"):
        examples[cls] = [
            {"doc_id": s.doc_id, "page": s.page_number, "description": s.description[:180]}
            for s in step_sample
            if s.quality_class == cls
        ][:5]

    return {
        "random_seed": seed,
        "docs_sampled": len(sampled_docs),
        "total_extracted_steps": len(all_new_steps),
        "exact_unique": exact_unique,
        "near_unique": norm_unique,
        "sample_size": len(step_sample),
        "sample_counts": dict(counts),
        "examples": examples,
    }


def main() -> None:
    print("=== 1. ClinicalStep Reassessment (220-node sample, seed=2026) ===")
    step_report = reassess_clinical_steps(sample_size=220, seed=2026)
    Path("../audit/clinicalstep_reassessment.json").write_text(json.dumps(step_report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in step_report.items() if k != "examples"}, indent=2))

    print("=== 2. Separate Development Evaluation (19 questions) ===")
    dev_qs = [EvalQuestion(**x) for x in json.loads(Path("../evaluation/dev_questions.json").read_text(encoding="utf-8"))]
    dev_res = run_evaluation(questions=dev_qs)
    Path("../audit/dev_eval_results.json").write_text(json.dumps(dev_res, indent=2), encoding="utf-8")
    print("DEV:", json.dumps({k: v for k, v in dev_res.items() if k not in {"results", "retrieval_failures"}}, indent=2))

    print("=== 3. Separate Held-Out Evaluation (19 questions) ===")
    held_qs = [EvalQuestion(**x) for x in json.loads(Path("../evaluation/heldout_questions.json").read_text(encoding="utf-8"))]
    held_res = run_evaluation(questions=held_qs)
    Path("../audit/heldout_eval_results.json").write_text(json.dumps(held_res, indent=2), encoding="utf-8")
    print("HELDOUT:", json.dumps({k: v for k, v in held_res.items() if k not in {"results", "retrieval_failures"}}, indent=2))


if __name__ == "__main__":
    main()
