
import json
from collections import Counter

import networkx as nx

from src.config import PROJECT_ROOT
from src.data_loader import load_reports


def calculate_graph_coverage(graph, reports):

    expected_ids = {
        report.id
        for report in reports
    }

    semantic_sources = Counter()
    mention_sources = Counter()

    for _, _, data in graph.edges(data=True):

        report_id = data.get("source_id")

        if report_id not in expected_ids:
            continue

        relation = data.get("relation", "")

        if relation == "MENTIONS":
            mention_sources[report_id] += 1

        else:
            semantic_sources[report_id] += 1

    semantic_ids = set(semantic_sources)

    represented_ids = (
        semantic_ids | set(mention_sources)
    )

    total_reports = len(expected_ids)

    return {
        "total_reports": total_reports,

        "represented_reports":
            len(represented_ids),

        "source_coverage":
            len(represented_ids) / total_reports
            if total_reports else None,

        "semantic_source_coverage":
            len(semantic_ids) / total_reports
            if total_reports else None,

        "missing_report_ids":
            sorted(expected_ids - represented_ids),

        "reports_without_semantic_edges":
            sorted(expected_ids - semantic_ids),

        "semantic_edges_per_report": {
            report_id: semantic_sources[report_id]
            for report_id in sorted(expected_ids)
        },

        "mention_edges_per_report": {
            report_id: mention_sources[report_id]
            for report_id in sorted(expected_ids)
        },

        "node_count":
            graph.number_of_nodes(),

        "edge_count":
            graph.number_of_edges(),

        "self_loop_count":
            nx.number_of_selfloops(graph),

        "weakly_connected_components":
            nx.number_weakly_connected_components(graph)
    }


def main():

    reports = load_reports()

    graph_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "graph.json"
    )

    with open(
        graph_path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    graph = nx.node_link_graph(
        data["graph"],
        edges="edges"
    )

    coverage = calculate_graph_coverage(
        graph,
        reports
    )

    print("\nGRAPH COVERAGE ANALYSIS")
    print("=" * 50)

    print(json.dumps(
        coverage,
        indent=4
    ))

    print("\nREJECTED TRIPLETS")
    print("=" * 50)

    rejected = data.get(
        "metadata", {}
    ).get(
        "rejected_triplets", []
    )

    print(json.dumps(
        rejected,
        indent=4,
        ensure_ascii=False
    ))

    output_path = (
        PROJECT_ROOT
        / "results"
        / "experiments"
        / "baseline_v1"
        / "graph_coverage.json"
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
            coverage,
            file,
            indent=4
        )

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
