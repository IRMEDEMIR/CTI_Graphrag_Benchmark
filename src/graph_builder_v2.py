
import json
from pathlib import Path
import re

from time import perf_counter

import networkx as nx

from src.config import PROJECT_ROOT
from src.data_loader import load_reports
from src.graph_builder import normalize_entity
from src.graph_coverage import calculate_graph_coverage


ALIAS_RELATIONS = {
    "ALIAS",
    "ALIAS_OF",
    "ALSO_KNOWN_AS",
    "AKA",
    "SAME_AS"
}


class GraphBuilderV2:

    def __init__(self, baseline_path=None):

        self.baseline_path = Path(baseline_path) if baseline_path is not None else (
            PROJECT_ROOT / "results" / "experiments" / "baseline_v1" / "graph.json"
        )

        self.graph = nx.MultiDiGraph()

        self.baseline_metadata = {}

        self.build_time = 0.0

        self.preserved_aliases = []

    def load_baseline(self):

        input_path = self.baseline_path

        if not input_path.exists():

            raise FileNotFoundError(
                f"Baseline graph not found: {input_path}"
            )

        with open(
            input_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        self.graph = nx.node_link_graph(
            data["graph"],
            edges="edges"
        )

        self.baseline_metadata = data["metadata"]

        for node, attributes in self.graph.nodes(
            data=True
        ):

            attributes["node_type"] = "entity"

            attributes["aliases"] = sorted(
                set(attributes.get("aliases", []))
                | {str(node)}
            )

    @staticmethod
    def contains_entity(text, entity):

        pattern = (
            r"(?<!\w)"
            + re.escape(entity)
            + r"(?!\w)"
        )

        return bool(
            re.search(
                pattern,
                text,
                flags=re.IGNORECASE
            )
        )

    def preserve_aliases(self, reports):

        reports_by_id = {
            report.id: report
            for report in reports
        }

        rejected_triplets = (
            self.baseline_metadata.get(
                "rejected_triplets",
                []
            )
        )

        for item in rejected_triplets:

            if item.get("reason") != (
                "Self-loop after normalization"
            ):
                continue

            triplet = item.get("triplet", {})

            predicate = (
                triplet.get("predicate", "")
                .strip()
                .upper()
            )

            if predicate not in ALIAS_RELATIONS:
                continue

            subject = triplet.get("subject", "")
            obj = triplet.get("object", "")

            evidence = triplet.get("evidence", "")
            report_id = item.get("report_id")

            report = reports_by_id.get(report_id)

            if not report or not evidence:
                continue

            if evidence not in report.text:
                continue

            if not subject or not obj:
                continue

            if not (
                self.contains_entity(evidence, subject)
                and self.contains_entity(evidence, obj)
            ):
                continue

            canonical_subject = normalize_entity(
                subject
            )

            canonical_object = normalize_entity(
                obj
            )

            if canonical_subject != canonical_object:
                continue

            if canonical_subject not in self.graph:
                continue

            node = self.graph.nodes[
                canonical_subject
            ]

            aliases = set(
                node.get("aliases", [])
            )

            aliases.update([
                subject,
                obj
            ])

            node["aliases"] = sorted(aliases)

            self.preserved_aliases.append({
                "entity": canonical_subject,
                "aliases": sorted(aliases),
                "source_id": report_id,
                "evidence": evidence
            })

    def add_document_nodes(self, reports):

        for report in reports:

            document_id = f"report::{report.id}"

            self.graph.add_node(
                document_id,
                node_type="document",
                entity_type="Document",
                report_id=report.id,
                title=report.title,
                source=report.source,
                date=report.date
            )

    def add_mention_edges(self, reports):

        entity_nodes = [
            (node, attributes)
            for node, attributes
            in self.graph.nodes(data=True)
            if attributes.get("node_type") == "entity"
        ]

        for report in reports:

            document_id = f"report::{report.id}"

            for entity, attributes in entity_nodes:

                aliases = set(
                    attributes.get("aliases", [])
                )

                aliases.add(str(entity))

                matched_aliases = sorted([
                    alias
                    for alias in aliases
                    if alias
                    and self.contains_entity(
                        report.text,
                        alias
                    )
                ])

                if not matched_aliases:
                    continue

                self.graph.add_edge(
                    document_id,
                    entity,
                    relation="MENTIONS",
                    edge_type="document_entity",
                    source_id=report.id,
                    source=report.source,
                    evidence=report.text,
                    matched_aliases=matched_aliases
                )

    def build(self, reports):

        self.preserved_aliases.clear()

        start = perf_counter()

        self.load_baseline()

        self.preserve_aliases(reports)

        self.add_document_nodes(reports)

        self.add_mention_edges(reports)

        self.build_time = perf_counter() - start

        return self.graph

    def save(self, reports, output_path=None, *, overwrite=True):

        coverage = calculate_graph_coverage(
            self.graph,
            reports
        )

        entity_count = sum(
            attributes.get("node_type") == "entity"
            for _, attributes
            in self.graph.nodes(data=True)
        )

        document_count = sum(
            attributes.get("node_type") == "document"
            for _, attributes
            in self.graph.nodes(data=True)
        )

        mention_count = sum(
            attributes.get("relation") == "MENTIONS"
            for _, _, attributes
            in self.graph.edges(data=True)
        )

        semantic_edge_count = (
            self.graph.number_of_edges()
            - mention_count
        )

        baseline_build_time = (
            self.baseline_metadata.get(
                "build_time_seconds",
                0.0
            )
        )

        metadata = {
            "version": "V2.1",

            "construction_method":
                "Deterministic baseline graph enrichment",

            "node_count":
                self.graph.number_of_nodes(),

            "edge_count":
                self.graph.number_of_edges(),

            "entity_node_count": entity_count,

            "document_node_count": document_count,

            "semantic_edge_count": semantic_edge_count,

            "mention_edge_count": mention_count,

            "density":
                nx.density(self.graph),

            "self_loop_count":
                nx.number_of_selfloops(self.graph),

            "weakly_connected_components":
                nx.number_weakly_connected_components(
                    self.graph
                ),

            "baseline_build_time_seconds":
                baseline_build_time,

            "enrichment_time_seconds":
                self.build_time,

            "build_time_seconds":
                baseline_build_time + self.build_time,

            "preserved_aliases":
                self.preserved_aliases,

            "rejected_triplets":
                self.baseline_metadata.get(
                    "rejected_triplets", []
                ),

            "extraction_errors":
                self.baseline_metadata.get(
                    "extraction_errors", []
                ),

            "coverage": coverage
        }

        output = {
            "graph": nx.node_link_data(
                self.graph,
                edges="edges"
            ),
            "metadata": metadata
        }

        output_path = Path(output_path) if output_path is not None else (
            PROJECT_ROOT / "data" / "processed" / "graph_v2.json"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_path,
            "w" if overwrite else "x",
            encoding="utf-8"
        ) as file:

            json.dump(
                output,
                file,
                indent=4,
                ensure_ascii=False
            )

        return output_path, metadata


def main():

    reports = load_reports()

    builder = GraphBuilderV2()

    builder.build(reports)

    output_path, metadata = builder.save(
        reports
    )

    print("\nGRAPH V2.1 CONSTRUCTION")
    print("=" * 60)

    print(json.dumps(
        metadata,
        indent=4,
        ensure_ascii=False
    ))

    print("\nPRESERVED ENTITY ALIASES")
    print("=" * 60)

    for item in builder.preserved_aliases:

        print(
            item["entity"],
            "->",
            item["aliases"],
            f"({item['source_id']})"
        )

    print("\nDOCUMENT-ENTITY CONNECTIONS")
    print("=" * 60)

    for subject, obj, data in builder.graph.edges(
        data=True
    ):

        if data.get("relation") == "MENTIONS":

            print(
                f"{subject} "
                f"--[MENTIONS]--> {obj}"
            )

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
