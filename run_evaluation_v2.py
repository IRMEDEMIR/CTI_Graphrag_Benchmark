
import argparse
import json

from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT, get_settings

from src.data_loader import load_reports

from src.evaluator import (
    Evaluator,
    load_questions
)

from src.graph_rag_v2 import GraphRAGV2


def save_json(data, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nSaved: {output_path}")


def validate_questions(reports, questions):

    report_ids = {
        report.id
        for report in reports
    }

    for question in questions:

        invalid_ids = (
            set(question.relevant_report_ids)
            - report_ids
        )

        if invalid_ids:

            raise ValueError(
                f"{question.id}: "
                f"Unknown report IDs: "
                f"{sorted(invalid_ids)}"
            )


def run_single_test(rag, question):

    print("\nSINGLE QUESTION TEST")
    print("=" * 60)

    print(f"Question ID: {question.id}")

    print(f"Question: {question.question}")

    print(
        f"Expected reports: "
        f"{question.relevant_report_ids}"
    )

    result = rag.answer(
        question.question
    )

    result["question_id"] = question.id

    result["ground_truth"] = (
        question.ground_truth
    )

    result["relevant_report_ids"] = (
        question.relevant_report_ids
    )

    result["answerable"] = (
        question.answerable
    )

    result["required_facts"] = (
        question.required_facts
    )

    print("\nSEED ENTITIES")
    print("=" * 60)

    print(result["seed_entities"])

    print("\nRETRIEVED REPORTS")
    print("=" * 60)

    print(result["retrieved_report_ids"])

    print("\nCONTEXT")
    print("=" * 60)

    print(result["context"])

    print("\nGENERATED ANSWER")
    print("=" * 60)

    print(result["answer"])

    print("\nGROUND TRUTH")
    print("=" * 60)

    print(result["ground_truth"])

    print("\nPERFORMANCE")
    print("=" * 60)

    performance = {
        "retrieval_time_seconds":
            result["retrieval_time_seconds"],

        "ranking_time_seconds":
            result["ranking_time_seconds"],

        "generation_time_seconds":
            result["generation_time_seconds"],

        "total_time_seconds":
            result["total_time_seconds"],

        "context_characters":
            result["context_characters"],

        "usage_metadata":
            result["usage_metadata"]
    }

    print(json.dumps(
        performance,
        indent=4,
        ensure_ascii=False
    ))

    output_path = (
        PROJECT_ROOT
        / "results"
        / "answers"
        / f"graph_rag_v2_{question.id}.json"
    )

    save_json(
        result,
        output_path
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "GraphRAG V2 End-to-End Evaluation"
        )
    )

    parser.add_argument(
        "--mode",
        choices=["test", "full"],
        default="test"
    )

    parser.add_argument(
        "--question-id",
        default="Q010"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=2
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=3
    )

    args = parser.parse_args()

    if args.k <= 0 or args.depth <= 0:

        parser.error(
            "k and depth must be positive."
        )

    settings = get_settings()

    reports = load_reports()

    questions = load_questions()

    validate_questions(
        reports,
        questions
    )

    print("\nGRAPHRAG V2 CONFIGURATION")
    print("=" * 60)

    print(f"Model: {settings.gemini_model}")

    print(f"Reports: {len(reports)}")

    print(f"Questions: {len(questions)}")

    print(f"Top-K: {args.k}")

    print(f"Max depth: {args.depth}")

    print("Graph weight: 0.70")

    print("BM25 weight: 0.30")

    print("Coverage weight: 0.00")

    rag = GraphRAGV2(
        reports=reports,
        k=args.k,
        max_depth=args.depth,
        graph_weight=0.70,
        lexical_weight=0.30,
        coverage_weight=0.0
    )

    # Single question test
    if args.mode == "test":

        question = next(
            (
                item
                for item in questions
                if item.id == args.question_id
            ),
            None
        )

        if question is None:

            raise ValueError(
                f"Question not found: "
                f"{args.question_id}"
            )

        run_single_test(
            rag,
            question
        )

        return

    # Full evaluation
    print("\nFULL END-TO-END EVALUATION")
    print("=" * 60)

    evaluator = Evaluator(
        questions=questions,
        k=args.k
    )

    evaluation = evaluator.evaluate_system(rag)

    evaluation["experiment_config"] = {
        "system": "GraphRAG V2",

        "retrieval_version":
            "V2.3-Graph-BM25",

        "dataset_role":
            "development_pilot",

        "model":
            settings.gemini_model,

        "question_count":
            len(questions),

        "report_count":
            len(reports),

        "k": args.k,

        "max_depth": args.depth,

        "graph_weight": 0.70,

        "lexical_weight": 0.30,

        "coverage_weight": 0.0,

        "bm25_k1": 1.5,

        "bm25_b": 0.75,

        "context_format":
            "Original report text with report IDs",

        "shared_answer_prompt": True,

        "evaluated_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat()
    }

    output_path = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / (
            f"graph_rag_v2_evaluation"
            f"_k{args.k}_d{args.depth}.json"
        )
    )

    save_json(
        evaluation,
        output_path
    )

    print("\nEVALUATION SUMMARY")
    print("=" * 60)

    print(json.dumps(
        evaluation["summary"],
        indent=4,
        ensure_ascii=False
    ))


if __name__ == "__main__":
    main()
