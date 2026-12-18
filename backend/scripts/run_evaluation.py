"""CLI script to generate verified evaluation dataset and run retrieval/Q&A evaluation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.evaluator import build_verified_eval_dataset, run_evaluation


def main() -> None:
    print("=== Building Verified Evaluation Dataset from Ingested ICMR Guidelines ===")
    questions = build_verified_eval_dataset()
    print(f"Generated {len(questions)} evaluation questions.")

    print("=== Running Hybrid Retrieval & Groundedness Evaluation ===")
    summary = run_evaluation(questions=questions)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
