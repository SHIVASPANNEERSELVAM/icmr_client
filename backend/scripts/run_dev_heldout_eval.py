"""Run separate evaluations on 19 dev and 19 held-out questions while preserving the 38-question report."""

import json
import os
import shutil
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.evaluator import EvalQuestion, run_evaluation, split_dev_heldout_questions


def main() -> None:
    full_qs = [EvalQuestion(**x) for x in json.loads(Path("../evaluation/test_questions.json").read_text(encoding="utf-8"))]
    dev_qs, held_qs = split_dev_heldout_questions(full_qs)
    print(f"Split {len(full_qs)} questions -> {len(dev_qs)} dev, {len(held_qs)} held-out.")

    # Preserve original 38-question report and results
    orig_md = Path("../evaluation/evaluation_report.md").read_text(encoding="utf-8")
    orig_json = Path("data/processed/evaluation_results.json").read_text(encoding="utf-8")

    try:
        dev_res = run_evaluation(questions=dev_qs)
        Path("../audit/dev_eval_results.json").write_text(json.dumps(dev_res, indent=2), encoding="utf-8")
        print("DEV_METRICS:", json.dumps({k: v for k, v in dev_res.items() if k not in {"results", "retrieval_failures"}}, indent=2))

        held_res = run_evaluation(questions=held_qs)
        Path("../audit/heldout_eval_results.json").write_text(json.dumps(held_res, indent=2), encoding="utf-8")
        print("HELDOUT_METRICS:", json.dumps({k: v for k, v in held_res.items() if k not in {"results", "retrieval_failures"}}, indent=2))
    finally:
        Path("../evaluation/evaluation_report.md").write_text(orig_md, encoding="utf-8")
        Path("data/processed/evaluation_results.json").write_text(orig_json, encoding="utf-8")
        shutil.rmtree("data/scratch_reassess", ignore_errors=True)


if __name__ == "__main__":
    main()
