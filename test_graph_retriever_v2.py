
import json

from time import perf_counter

from src.data_loader import load_reports
from src.evaluator import load_questions

from src.graph_retriever import GraphRetriever
from src.graph_retriever_v2 import GraphRetrieverV2

from src.metrics import (
    evaluate_retrieval,
    mean_metric
)

from src.config import PROJECT_ROOT


def evaluate_retriever(
    retriever,
    questions,
    system_name
):

    results = []

    print("\n" + "=" * 60)
    print(system_name)
    print("=" * 60)

    for question in questions:

        start = perf_counter()

        result = retriever.retrieve(
            question.question
        )

        retrieval_time = (
            perf_counter() - start
        )

        retrieved_ids = [
            report.id
            for report in result["reports"]
        ]

        metrics = None

        if question.answerable:

            metrics = evaluate_retrieval(
                retrieved_ids=retrieved_ids,
                relevant_ids=question.relevant_report_ids,
                k=retriever.k
            )

        item = {
            "question_id": question.id,

            "category": question.category,

            "question": question.question,

            "answerable": question.answerable,

            "seed_entities":
                result["seed_entities"],

            "seed_matches":
                result.get("seed_matches", []),

            "retrieved_report_ids":
                retrieved_ids,

            "relevant_report_ids":
                question.relevant_report_ids,

            "report_scores":
                result["report_scores"],

            "report_seed_support":
                result.get(
                    "report_seed_support", {}
                ),

            "retrieval_time_seconds":
                retrieval_time,

            "retrieval_metrics": metrics
        }

        results.append(item)

        print(f"\n{question.id}")

        print(
            "  Seeds:",
            item["seed_entities"]
        )

        print(
            "  Matches:",
            item["seed_matches"]
        )

        print(
            "  Retrieved:",
            retrieved_ids
        )

        print(
            "  Expected:",
            question.relevant_report_ids
        )

        print(
            "  Scores:",
            item["report_scores"]
        )

        print(
            "  Recall:",
            metrics["recall_at_k"]
            if metrics else None
        )

    answerable_results = [
        result
        for result in results
        if result["answerable"]
    ]

    summary = {
        "system": system_name,

        "question_count": len(results),

        "answerable_count":
            len(answerable_results),

        "k": retriever.k,

        "max_depth": retriever.max_depth,

        "mean_retrieval_time_seconds":
            mean_metric([
                item["retrieval_time_seconds"]
                for item in results
            ]),

        "empty_seed_count":
            sum(
                not item["seed_entities"]
                for item in results
            )
    }

    metric_names = [
        "precision_at_k",
        "recall_at_k",
        "f1_score",
        "reciprocal_rank",
        "hit_at_k"
    ]

    for metric in metric_names:

        summary[f"mean_{metric}"] = mean_metric([
            item["retrieval_metrics"][metric]
            for item in answerable_results
        ])

    print("\nSUMMARY")

    print(json.dumps(
        summary,
        indent=4
    ))

    return {
        "summary": summary,
        "results": results
    }


def main():

    reports = load_reports()

    questions = load_questions()

    retriever_v1 = GraphRetriever(
        reports=reports,
        max_depth=3,
        k=2
    )

    retriever_v2 = GraphRetrieverV2(
        reports=reports,
        max_depth=3,
        k=2
    )

    results_v1 = evaluate_retriever(
        retriever_v1,
        questions,
        "GraphRAG V1"
    )

    results_v2 = evaluate_retriever(
        retriever_v2,
        questions,
        "GraphRAG V2.2"
    )

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "experiments"
        / "graph_v2"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    experiments = [
        (
            "retrieval_v1.json",
            results_v1
        ),
        (
            "retrieval_v2_2.json",
            results_v2
        )
    ]

    for filename, results in experiments:

        output_path = output_dir / filename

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

    print("\nRECALL COMPARISON")
    print("=" * 60)

    print(
        f"{'Question':<12}"
        f"{'V1':<12}"
        f"{'V2.2':<12}"
    )

    for old, new in zip(
        results_v1["results"],
        results_v2["results"]
    ):

        if not old["answerable"]:
            continue

        old_recall = old[
            "retrieval_metrics"
        ]["recall_at_k"]

        new_recall = new[
            "retrieval_metrics"
        ]["recall_at_k"]

        print(
            f"{old['question_id']:<12}"
            f"{old_recall:<12.2f}"
            f"{new_recall:<12.2f}"
        )


if __name__ == "__main__":
    main()
