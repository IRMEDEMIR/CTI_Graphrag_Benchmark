
import argparse
import json

from src.data_loader import load_reports
from src.classic_rag import ClassicRAG
from src.graph_rag import GraphRAG
from src.evaluator import Evaluator, load_questions


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--system",
        choices=["classic", "graph", "both"],
        default="both"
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
        parser.error("k and depth must be positive.")

    reports = load_reports()
    questions = load_questions()

    report_ids = {
        report.id
        for report in reports
    }

    for question in questions:

        unknown_ids = (
            set(question.relevant_report_ids)
            - report_ids
        )

        if unknown_ids:
            raise ValueError(
                f"{question.id}: Unknown report IDs: "
                f"{unknown_ids}"
            )

        if question.answerable and not question.relevant_report_ids:
            raise ValueError(
                f"{question.id}: Missing relevant reports."
            )

    print("\nReports:", len(reports))
    print("Questions:", len(questions))
    print("Top-K:", args.k)

    evaluator = Evaluator(
        questions=questions,
        k=args.k
    )

    if args.system in ["classic", "both"]:

        print("\n" + "=" * 60)
        print("CLASSIC RAG EVALUATION")
        print("=" * 60)

        classic_rag = ClassicRAG(
            reports,
            k=args.k
        )

        classic_results = evaluator.evaluate_system(
            classic_rag
        )

        evaluator.save(
            classic_results,
            f"classic_rag_evaluation_k{args.k}.json"
        )

        print(json.dumps(
            classic_results["summary"],
            indent=4
        ))

    if args.system in ["graph", "both"]:

        print("\n" + "=" * 60)
        print("GRAPH RAG EVALUATION")
        print("=" * 60)

        graph_rag = GraphRAG(
            reports,
            k=args.k,
            max_depth=args.depth
        )

        graph_results = evaluator.evaluate_system(
            graph_rag
        )

        evaluator.save(
            graph_results,
            f"graph_rag_evaluation_k{args.k}_d{args.depth}.json"
        )

        print(json.dumps(
            graph_results["summary"],
            indent=4
        ))


if __name__ == "__main__":
    main()
