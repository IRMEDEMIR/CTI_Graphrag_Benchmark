
import json
import re

from collections import deque, defaultdict
from time import perf_counter

import networkx as nx

from src.config import PROJECT_ROOT


class GraphRetriever:

    def __init__(self, reports, max_depth=3, k=2, *, graph_path=None):

        self.max_depth = max_depth
        self.k = k

        self.reports = {
            report.id: report
            for report in reports
        }

        explicit_path = graph_path is not None
        if graph_path is None:
            graph_path = (
                PROJECT_ROOT
                / "data"
                / "processed"
                / "graph.json"
            )

        start = perf_counter()

        with open(
            graph_path,
            "r",
            encoding="utf-8"
        ) as file:
            data = json.load(file)

        self.graph = nx.node_link_graph(
            data["graph"],
            edges="edges"
        )

        self.metadata = data["metadata"]

        if explicit_path:
            for _, _, attributes in self.graph.edges(data=True):
                report_id = attributes.get("source_id")
                evidence = attributes.get("evidence")
                if (report_id not in self.reports or not evidence
                        or evidence not in self.reports[report_id].text):
                    raise ValueError(f"Graph/report mismatch: {report_id}")

        self.loading_time = perf_counter() - start

        self.aliases = {
            "midnight blizzard": "APT29",
            "forced authentication": "T1187",
            "log4shell": "CVE-2021-44228",
            "outlook": "microsoft outlook",
            "log4j": "apache log4j"
        }

    @staticmethod
    def contains_entity(question, entity):

        pattern = (
            r"(?<!\w)"
            + re.escape(entity.casefold())
            + r"(?!\w)"
        )

        return bool(
            re.search(pattern, question.casefold())
        )

    def find_seed_entities(self, question):

        seeds = set()

        # Match canonical graph entities
        for node in self.graph.nodes():

            if self.contains_entity(question, node):
                seeds.add(node)

        # Match alternative entity names
        for alias, canonical in self.aliases.items():

            if (
                canonical in self.graph
                and self.contains_entity(question, alias)
            ):
                seeds.add(canonical)

        return sorted(seeds)

    def traverse(self, seed):

        distances = {seed: 0}
        queue = deque([seed])

        while queue:

            current = queue.popleft()
            depth = distances[current]

            if depth >= self.max_depth:
                continue

            neighbors = (
                set(self.graph.successors(current))
                | set(self.graph.predecessors(current))
            )

            for neighbor in sorted(neighbors):

                if neighbor not in distances:

                    distances[neighbor] = depth + 1
                    queue.append(neighbor)

        return distances

    def retrieve(self, question):

        seeds = self.find_seed_entities(question)

        report_support = defaultdict(dict)
        retrieved_edges = {}

        for seed in seeds:

            distances = self.traverse(seed)

            for subject, obj, key, data in self.graph.edges(
                keys=True,
                data=True
            ):

                if (
                    subject not in distances
                    or obj not in distances
                ):
                    continue

                distance = min(
                    distances[subject],
                    distances[obj]
                )

                if distance >= self.max_depth:
                    continue

                report_id = data["source_id"]

                if report_id not in self.reports:
                    continue

                score = 1.0 / (distance + 1)

                previous_score = report_support[
                    report_id
                ].get(seed, 0.0)

                report_support[report_id][seed] = max(
                    previous_score,
                    score
                )

                edge_id = (subject, obj, key)

                if edge_id not in retrieved_edges:

                    retrieved_edges[edge_id] = {
                        "subject": subject,
                        "relation": data["relation"],
                        "object": obj,
                        "source_id": report_id,
                        "evidence": data["evidence"],
                        "distance": distance
                    }

                else:

                    retrieved_edges[edge_id]["distance"] = min(
                        retrieved_edges[edge_id]["distance"],
                        distance
                    )

        report_scores = {
            report_id: sum(seed_scores.values())
            for report_id, seed_scores
            in report_support.items()
        }

        ranked_reports = sorted(
            report_scores,
            key=lambda report_id: (
                -report_scores[report_id],
                report_id
            )
        )

        selected_ids = ranked_reports[:self.k]

        selected_reports = [
            self.reports[report_id]
            for report_id in selected_ids
        ]

        selected_edges = [
            edge
            for edge in retrieved_edges.values()
            if edge["source_id"] in selected_ids
        ]

        return {
            "seed_entities": seeds,
            "reports": selected_reports,
            "report_scores": report_scores,
            "retrieved_edges": selected_edges,
            "candidate_report_count": len(ranked_reports)
        }
