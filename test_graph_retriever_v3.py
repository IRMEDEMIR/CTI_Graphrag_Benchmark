
import json

from src.config import PROJECT_ROOT

from src.data_loader import load_reports

from src.evaluator import load_questions

from src.graph_retriever import GraphRetriever

from src.graph_retriever_v2 import GraphRetrieverV2

from src.graph_retriever_v3 import GraphRetrieverV3

from test_graph_retriever_v2 import evaluate_retriever


def main():

    reports = load_reports()

    questions = load_questions()

    experiments = [

        (
            "retrieval_v1",
            "GraphRAG V1",
            GraphRetriever(
                reports=reports,
                max_depth=3,
                k=2
            )
        ),

        (
            "retrieval_v2_2",
            "GraphRAG V2.2",
            GraphRetrieverV2(
                reports=reports,
                max_depth=3,
                k=2
            )
        ),

        (
            "retrieval_v2_3_lexical",
            "V2.3 - Graph + BM25",
            GraphRetrieverV3(
                reports=reports,
                max_depth=3,
                k=2,
                graph_weight=0.70,
                lexical_weight=0.30,
                coverage_weight=0.0
            )
        ),

        (
            "retrieval_v2_3_coverage",
            "V2.3 - Graph + Coverage",
            GraphRetrieverV3(
                reports=reports,
                max_depth=3,
                k=2,
                graph_weight=0.80,
                lexical_weight=0.0,
                coverage_weight=0.20
            )
        ),

        (
            "retrieval_v2_3",
            "GraphRAG V2.3",
            GraphRetrieverV3(
                reports=reports,
                max_depth=3,
                k=2,
                graph_weight=0.50,
                lexical_weight=0.30,
                coverage_weight=0.20
            )
        )
    ]

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "experiments"
        / "graph_v2_3"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = {}

    for filename, system_name, retriever in experiments:

        results = evaluate_retriever(
            retriever,
            questions,
            system_name
        )

        if isinstance(
            retriever,
            GraphRetrieverV3
        ):

            diagnostics = []

            for question in questions:

                result = retriever.retrieve(
                    question.question
                )

                diagnostics.append({
                    "question_id": question.id,

                    "question": question.question,

                    "retrieved_report_ids": [
                        report.id
                        for report in result["reports"]
                    ],

                    "expected_report_ids":
                        question.relevant_report_ids,

                    "seed_entities":
                        result["seed_entities"],

                    "covered_seeds":
                        result["covered_seeds"],

                    "seed_coverage":
                        result["seed_coverage"],

                    "graph_scores":
                        result["report_scores"],

                    "lexical_scores":
                        result["lexical_scores"],

                    "final_scores":
                        result["final_scores"],

                    "ranking_trace":
                        result["ranking_trace"]
                })

            results["ranking_diagnostics"] = (
                diagnostics
            )

            results["ranking_config"] = {
                "graph_weight":
                    retriever.ranker.graph_weight,

                "lexical_weight":
                    retriever.ranker.lexical_weight,

                "coverage_weight":
                    retriever.ranker.coverage_weight,

                "ranker_indexing_time_seconds":
                    retriever.ranker_indexing_time
            }

        all_results[filename] = results

        output_path = (
            output_dir / f"{filename}.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(f"\nSaved: {output_path}")

    print("\nFINAL RETRIEVAL COMPARISON")
    print("=" * 90)

    print(
        f"{'System':<30}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'MRR':<12}"
    )

    for results in all_results.values():

        summary = results["summary"]

        print(
            f"{summary['system']:<30}"
            f"{summary['mean_precision_at_k']:<12.4f}"
            f"{summary['mean_recall_at_k']:<12.4f}"
            f"{summary['mean_f1_score']:<12.4f}"
            f"{summary['mean_reciprocal_rank']:<12.4f}"
        )

    print("\nQUESTION-LEVEL RECALL COMPARISON")
    print("=" * 90)

    print(
        f"{'Question':<12}"
        f"{'V1':<12}"
        f"{'V2.2':<12}"
        f"{'Lexical':<12}"
        f"{'Coverage':<12}"
        f"{'V2.3':<12}"
    )

    for index, question in enumerate(questions):

        if not question.answerable:
            continue

        values = []

        for results in all_results.values():

            recall = results["results"][index][
                "retrieval_metrics"
            ]["recall_at_k"]

            values.append(recall)

        print(
            f"{question.id:<12}"
            + "".join(
                f"{value:<12.2f}"
                for value in values
            )
        )

    print("\nQ013 RANKING DIAGNOSTICS")
    print("=" * 90)

    for filename in [
        "retrieval_v2_3_lexical",
        "retrieval_v2_3_coverage",
        "retrieval_v2_3"
    ]:

        results = all_results[filename]

        for item in results["ranking_diagnostics"]:

            if item["question_id"] == "Q013":

                print(
                    "\n",
                    results["summary"]["system"]
                )

                print(json.dumps(
                    item,
                    indent=4,
                    ensure_ascii=False
                ))

    summary_path = (
        output_dir / "comparison_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                name: results["summary"]
                for name, results
                in all_results.items()
            },
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nSaved: {summary_path}")


if __name__ == "__main__":
    main()
