from __future__ import annotations

import csv
from pathlib import Path

from test_agent import run_agent

HOUSING_FIXED_QUESTIONS = [
    "What is the average median house value across the dataset?",
    "Which ocean proximity category has the highest average median house value?",
    "What are the minimum, maximum, and median values of median house value?",
    "How does median income vary across different ocean proximity categories?",
    "Which geographic areas (based on latitude and longitude ranges) have the highest average house prices?",
    "How does population density (defined as population per household) relate to median house value?",
    "Identify the top 5 most expensive geographic areas and explain the key factors contributing to their high prices.",
    "Find coastal areas where house prices are relatively low despite proximity to the ocean. What factors might explain this?",
    "Identify areas with similar median income levels but significantly different median house value. What factors might explain these differences?",
]

CUSTOM_FIXED_QUESTIONS = [
    "What is the average alcohol content across the dataset?",
    "Which wine class has the highest average proline?",
    "What are the minimum, maximum, and median values of color_intensity?",
    "How do flavanoids vary across different wine classes?",
    "Which combinations of alcohol and color_intensity ranges have the highest average proline?",
    "How does the ratio of total_phenols to flavanoids relate to class distribution?",
    "Identify the top 5 most chemically concentrated wine profiles and explain the key factors behind their ranking.",
    "Find wines with relatively low alcohol but high color_intensity. What factors might explain this pattern?",
    "Identify wines with similar alcohol levels but significantly different proline values. What other attributes might explain the difference?",
]


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    jobs = [
        ("housing", project_dir / "housing.csv", HOUSING_FIXED_QUESTIONS),
        ("custom_wine", project_dir / "custom_dataset.csv", CUSTOM_FIXED_QUESTIONS),
    ]

    rows: list[dict[str, str]] = []
    for dataset_name, csv_path, questions in jobs:
        for question in questions:
            result = run_agent(question, str(csv_path))
            rows.append(
                {
                    "dataset_name": dataset_name,
                    "question": question,
                    "generated_code": result["generated_code"],
                    "final_answer": result["final_answer"],
                }
            )

    output_path = project_dir / "results.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["dataset_name", "question", "generated_code", "final_answer"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
