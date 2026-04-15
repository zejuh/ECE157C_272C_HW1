from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent import build_agent


def run_agent(question: str, csv_path: str) -> dict:
    app = build_agent()
    state = app.invoke(
        {
            "question": question,
            "csv_path": csv_path,
            "retry_count": 0,
        }
    )
    return {
        "generated_code": state["generated_code"],
        "execution_result": state["execution_result"],
        "evaluation": state["evaluation"],
        "final_answer": state["final_answer"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CSV QA agent on a question.")
    parser.add_argument("question", help="Natural-language question to answer")
    parser.add_argument(
        "--csv-path",
        default=str(Path(__file__).with_name("housing.csv")),
        help="Path to the CSV dataset",
    )
    args = parser.parse_args()

    result = run_agent(args.question, args.csv_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
