
import json
import re

from collections import deque, defaultdict
from time import perf_counter

import networkx as nx

from src.config import PROJECT_ROOT
from src.graph_retriever import GraphRetriever


class GraphRetrieverV2(GraphRetriever):

    def __init__(
        self,
        reports,
        max_depth=3,
        k=2,
        *,
        graph_path=None
    ):

        if max_depth <= 0 or k <= 0:
            raise ValueError(
                "max_depth and k must be positive."
            )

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
                / "graph_v2.json"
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

        # Entity nodes only.
        self.entity_nodes = {
            node
            for node, attributes
            in self.graph.nodes(data=True)
            if attributes.get("node_type") == "entity"
        }

        # Semantic graph without document nodes.
        self.semantic_graph = nx.MultiDiGraph()

        self.semantic_graph.add_nodes_from(
            (
                node,
                dict(self.graph.nodes[node])
            )
            for node in self.entity_nodes
        )

        for subject, obj, key, attributes in (
            self.graph.edges(keys=True, data=True)
        ):

            if (
                subject in self.entity_nodes
                and obj in self.entity_nodes
                and attributes.get("relation") != "MENTIONS"
            ):

                self.semantic_graph.add_edge(
                    subject,
                    obj,
                    key=key,
                    **attributes
                )

        self.entity_aliases = (
            self.build_alias_index()
        )

        self.loading_time = (
            perf_counter() - start
        )

    def build_alias_index(self):

        alias_index = {}

        # Preserve the matching capabilities of V1.
        legacy_aliases = {
            "midnight blizzard": "APT29",
            "forced authentication": "T1187",
            "log4shell": "CVE-2021-44228",
            "outlook": "microsoft outlook",
            "log4j": "apache log4j"
        }

        for entity in sorted(self.entity_nodes):

            attributes = self.graph.nodes[entity]

            aliases = set(
                attributes.get("aliases", [])
            )

            aliases.add(str(entity))

            for alias, canonical in (
                legacy_aliases.items()
            ):

                if canonical == entity:
                    aliases.add(alias)

            alias_index[entity] = sorted(
                aliases,
                key=lambda value: (
                    value.casefold(),
                    value
                )
            )

        return alias_index

    @staticmethod
    def tokenize(text):

        return re.findall(
            r"[a-z0-9]+",
            text.casefold()
        )

    @staticmethod
    def is_identifier(text):

        return bool(
            re.fullmatch(
                r"(?:CVE-\d{4}-\d+|"
                r"T\d{4}(?:\.\d{3})?|"
                r"APT\d+)",
                text,
                flags=re.IGNORECASE
            )
        )

    def flexible_match(
        self,
        question,
        alias,
        max_extra_tokens=1
    ):

        # Identifiers must match exactly.
        if self.is_identifier(alias):
            return False

        question_tokens = self.tokenize(
            question
        )

        alias_tokens = self.tokenize(
            alias
        )

        # Avoid broad single-token matching.
        if not 2 <= len(alias_tokens) <= 4:
            return False

        for start, token in enumerate(
            question_tokens
        ):

            if token != alias_tokens[0]:
                continue

            position = start
            extra_tokens = 0
            matched = True

            for expected in alias_tokens[1:]:

                found = False

                upper_bound = min(
                    len(question_tokens),
                    position
                    + max_extra_tokens
                    + 2
                )

                for index in range(
                    position + 1,
                    upper_bound
                ):

                    if (
                        question_tokens[index]
                        == expected
                    ):

                        extra_tokens += (
                            index - position - 1
                        )

                        position = index
                        found = True

                        break

                if (
                    not found
                    or extra_tokens > max_extra_tokens
                ):

                    matched = False
                    break

            if matched:
                return True

        return False

    def find_seed_matches(self, question):

        matches = {}

        for entity, aliases in (
            self.entity_aliases.items()
        ):

            if self.contains_entity(
                question,
                entity
            ):

                matches[entity] = {
                    "entity": entity,
                    "matched_alias": entity,
                    "match_type": "exact",
                    "confidence": 1.0
                }

                continue

            exact_aliases = [
                alias
                for alias in aliases
                if self.contains_entity(
                    question,
                    alias
                )
            ]

            if exact_aliases:

                best_alias = max(
                    exact_aliases,
                    key=len
                )

                matches[entity] = {
                    "entity": entity,
                    "matched_alias": best_alias,
                    "match_type": "alias",
                    "confidence": 1.0
                }

                continue

            flexible_aliases = [
                alias
                for alias in aliases
                if self.flexible_match(
                    question,
                    alias
                )
            ]

            if flexible_aliases:

                best_alias = max(
                    flexible_aliases,
                    key=len
                )

                matches[entity] = {
                    "entity": entity,
                    "matched_alias": best_alias,
                    "match_type": "flexible",
                    "confidence": 0.8
                }

        return matches

    def find_seed_entities(self, question):

        return sorted(
            self.find_seed_matches(
                question
            )
        )

    def traverse(self, seed):

        distances = {seed: 0}

        queue = deque([seed])

        while queue:

            current = queue.popleft()

            depth = distances[current]

            if depth >= self.max_depth:
                continue

            neighbors = (
                set(
                    self.semantic_graph.successors(
                        current
                    )
                )
                |
                set(
                    self.semantic_graph.predecessors(
                        current
                    )
                )
            )

            for neighbor in sorted(neighbors):

                if neighbor not in distances:

                    distances[neighbor] = (
                        depth + 1
                    )

                    queue.append(neighbor)

        return distances

    def retrieve(self, question):

        seed_matches = self.find_seed_matches(
            question
        )

        seeds = sorted(seed_matches)

        report_support = defaultdict(dict)

        retrieved_edges = {}

        def register_evidence(
            subject,
            obj,
            key,
            attributes,
            seed,
            distance
        ):

            report_id = attributes.get(
                "source_id"
            )

            if report_id not in self.reports:
                return

            confidence = seed_matches[
                seed
            ]["confidence"]

            score = (
                confidence / (distance + 1)
            )

            previous_score = (
                report_support[report_id]
                .get(seed, 0.0)
            )

            report_support[report_id][seed] = max(
                previous_score,
                score
            )

            edge_id = (
                subject,
                obj,
                key
            )

            if edge_id not in retrieved_edges:

                retrieved_edges[edge_id] = {
                    "subject": subject,
                    "relation": attributes["relation"],
                    "object": obj,
                    "source_id": report_id,
                    "evidence": attributes["evidence"],
                    "distance": distance
                }

            else:

                retrieved_edges[edge_id]["distance"] = min(
                    retrieved_edges[edge_id]["distance"],
                    distance
                )

        for seed in seeds:

            distances = self.traverse(seed)

            # Retrieve semantic relationship sources.
            for subject, obj, key, attributes in (
                self.semantic_graph.edges(
                    keys=True,
                    data=True
                )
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

                register_evidence(
                    subject,
                    obj,
                    key,
                    attributes,
                    seed,
                    distance
                )

            # Retrieve document mentions without
            # traversing through document nodes.
            for entity, distance in (
                distances.items()
            ):

                if distance >= self.max_depth:
                    continue

                for subject, obj, key, attributes in (
                    self.graph.in_edges(
                        entity,
                        keys=True,
                        data=True
                    )
                ):

                    if (
                        attributes.get("relation")
                        != "MENTIONS"
                    ):
                        continue

                    register_evidence(
                        subject,
                        obj,
                        key,
                        attributes,
                        seed,
                        distance
                    )

        report_scores = {
            report_id: sum(seed_scores.values())
            for report_id, seed_scores
            in report_support.items()
        }

        # Keep the V1 ranking strategy for now.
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

            "seed_matches": [
                seed_matches[seed]
                for seed in seeds
            ],

            "reports": selected_reports,

            "report_scores": report_scores,

            "report_seed_support": dict(
                report_support
            ),

            "retrieved_edges": selected_edges,

            "candidate_report_count":
                len(ranked_reports)
        }
