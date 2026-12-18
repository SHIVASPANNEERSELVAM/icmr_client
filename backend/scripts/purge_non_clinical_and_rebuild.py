"""Purge non-clinical administrative PDFs, rebuild clean KG & FAISS index, and run evaluation."""

import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.evaluator import build_verified_eval_dataset, run_evaluation
from app.graph.graph_manager import GraphManager
from app.ingestion.downloader import clean_icmr_title, infer_specialty
from app.retrieval.vector_store import FAISSVectorStore

NON_CLINICAL_KWS = (
    "notification", "telephone", "public notice", "workshop", "shortlisted",
    "interim report", "contact", "compendium", "directory", "adjunct faculty",
    "financial assistance", "holiday", "tender", "vacancy", "corrigendum", "press release",
    "mou", "moa", "annual report", "newsletter", "bulletin", "fellowship", "award",
    "whatsnew", "saransh", "sts2024", "addendun", "addendum", "letter of intent",
    "research integrity officers", "scientific advisory board", "cmr-cechr", "list of members",
)


def main() -> None:
    mpath = Path("data/processed/manifest.json")
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    docs = mdata["documents"]

    kept = {}
    purged = 0
    for doc_id, rec in docs.items():
        combined = f"{rec['title']} {rec['official_url']}".lower()
        if any(kw in combined for kw in NON_CLINICAL_KWS):
            purged += 1
            if rec.get("local_path"):
                Path(rec["local_path"]).unlink(missing_ok=True)
            (Path("data/processed") / f"{doc_id}.json").unlink(missing_ok=True)
            continue

        new_title = clean_icmr_title(rec["title"], rec["official_url"])
        pfile = Path("data/processed") / f"{doc_id}.json"
        if pfile.exists():
            pdata = json.loads(pfile.read_text(encoding="utf-8"))
            if new_title.lower() in {"view document", "here", "icmr standard treatment workflow"} and pdata.get("pages"):
                for h in (pdata["pages"][0].get("headings") or []):
                    if len(h) > 6 and not h.lower().startswith("standard treatment"):
                        new_title = h[:100]
                        break
            spec = infer_specialty(new_title, rec["official_url"])
            pdata["title"] = new_title
            pdata["specialty"] = spec
            for pg in pdata.get("pages", []):
                for ps in pg.get("passages", []):
                    ps["doc_title"] = new_title
                    ps["specialty"] = spec
            pfile.write_text(json.dumps(pdata, indent=2), encoding="utf-8")
        else:
            spec = infer_specialty(new_title, rec["official_url"])

        rec["title"] = new_title
        rec["specialty"] = spec
        kept[doc_id] = rec

    mdata["documents"] = kept
    mdata["total_documents"] = len(kept)
    mpath.write_text(json.dumps(mdata, indent=2), encoding="utf-8")
    print(f"Purged {purged} non-clinical documents; kept {len(kept)} clinical ICMR documents.")

    print("=== Rebuilding Knowledge Graph (with sentence-level extraction & boilerplate filter) ===")
    gm = GraphManager()
    kg_stats = gm.build_graph_from_processed(rebuild=True)
    print(json.dumps(kg_stats, indent=2))

    print("=== Rebuilding FAISS Vector Index ===")
    idx_stats = FAISSVectorStore().build_from_processed()
    print(json.dumps(idx_stats, indent=2))

    print("=== Running Evaluation ===")
    questions = build_verified_eval_dataset()
    summary = run_evaluation(questions=questions)
    print(json.dumps({k: v for k, v in summary.items() if k not in {"results", "retrieval_failures"}}, indent=2))


if __name__ == "__main__":
    main()
