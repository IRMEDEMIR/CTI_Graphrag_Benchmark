
import argparse
import json

import networkx as nx

from src.data_loader import load_reports
from src.llm import get_llm, get_text
from src.config import get_settings, PROJECT_ROOT

from src.classic_rag import ClassicRAG
from src.graph_builder import GraphBuilder
from src.graph_rag import GraphRAG


TEST_QUESTIONS = [
    "Which vulnerability was exploited by APT29?",

    "What mitigation measures can reduce the risk "
    "of forced authentication attacks associated "
    "with APT29?"
]


def save_results(results, filename):

    output_path = (
        PROJECT_ROOT
        / "results"
        / "answers"
        / filename
    )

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
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nSonuçlar kaydedildi: {output_path}")


def test_llm():

    settings = get_settings()
    llm = get_llm()

    print(f"\nModel: {settings.gemini_model}")

    response = llm.invoke(
        "Reply with exactly: "
        "Gemini connection successful."
    )

    print("Gemini yanıtı:", get_text(response))


def build_graph(reports):

    print("\n" + "=" * 60)
    print("KNOWLEDGE GRAPH CONSTRUCTION")
    print("=" * 60)

    builder = GraphBuilder()

    graph = builder.build(reports)

    output_path = builder.save()

    print("\nGraph Statistics")

    print("Node count:", graph.number_of_nodes())
    print("Edge count:", graph.number_of_edges())

    print(
        f"Build time: {builder.build_time:.4f} s"
    )

    print(
        "Rejected triplets:",
        len(builder.rejected_triplets)
    )

    print(
        "Extraction errors:",
        len(builder.extraction_errors)
    )

    print(
        "Graph density:",
        round(nx.density(graph), 4)
    )

    print(
        "Weakly connected components:",
        nx.number_weakly_connected_components(graph)
    )

    print(
        "Self-loop count:",
        nx.number_of_selfloops(graph)
    )

    print("\nConnected Components:")

    for index, component in enumerate(
        nx.weakly_connected_components(graph),
        start=1
    ):

        print(
            f"Component {index}:",
            sorted(component)
        )

    print("\nExtracted Relationships:")

    for subject, obj, data in graph.edges(data=True):

        print(
            f"{subject} "
            f"--[{data['relation']}]--> "
            f"{obj} "
            f"({data['source_id']})"
        )

    print(f"\nGraph saved: {output_path}")


def run_rag_test(rag, filename):

    results = []

    for question in TEST_QUESTIONS:

        result = rag.answer(question)

        results.append(result)

        print(f"\nSoru: {question}")

        print(f"\nYanıt: {result['answer']}")

        if "seed_entities" in result:

            print(
                "\nSeed Entities:",
                result["seed_entities"]
            )

        print(
            "\nGetirilen raporlar:",
            result["retrieved_report_ids"]
        )

        if "report_scores" in result:

            print(
                "Report Scores:",
                result["report_scores"]
            )

        print(
            "Retrieval Time: "
            f"{result['retrieval_time_seconds']:.4f} s"
        )

        print(
            "Generation Time: "
            f"{result['generation_time_seconds']:.4f} s"
        )

        print(
            "Total Time: "
            f"{result['total_time_seconds']:.4f} s"
        )

        print(
            "Token Usage:",
            result["usage_metadata"]
        )

        print("-" * 60)

    save_results(results, filename)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test-llm",
        action="store_true"
    )

    parser.add_argument(
        "--test-rag",
        action="store_true"
    )

    parser.add_argument(
        "--build-graph",
        action="store_true"
    )

    parser.add_argument(
        "--test-graph-rag",
        action="store_true"
    )

    args = parser.parse_args()

    reports = load_reports()

    print(
        f"\nYüklenen rapor sayısı: {len(reports)}"
    )

    for report in reports:

        print(f"- {report.id}: {report.title}")

    if args.test_llm:

        test_llm()

    if args.build_graph:

        build_graph(reports)

    if args.test_rag:

        print("\n" + "=" * 60)
        print("CLASSIC RAG TEST")
        print("=" * 60)

        rag = ClassicRAG(
            reports,
            k=2
        )

        run_rag_test(
            rag,
            "classic_rag_test.json"
        )

    if args.test_graph_rag:

        print("\n" + "=" * 60)
        print("GRAPH RAG TEST")
        print("=" * 60)

        rag = GraphRAG(
            reports,
            k=2,
            max_depth=3
        )

        run_rag_test(
            rag,
            "graph_rag_test.json"
        )


if __name__ == "__main__":
    main()
