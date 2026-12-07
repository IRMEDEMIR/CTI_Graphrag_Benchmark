
import math
import re

from collections import Counter


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "of", "to", "in", "on",
    "at", "by", "for", "from", "with", "through",
    "and", "or", "as", "that", "this", "these",
    "those", "it", "its", "which", "what", "how",
    "can", "could", "should", "would", "does",
    "do", "did", "has", "have", "had"
}


def tokenize(text):

    tokens = re.findall(
        r"[a-z0-9]+",
        text.casefold()
    )

    return [
        token
        for token in tokens
        if token not in STOPWORDS
    ]


def normalize_scores(scores):

    maximum = max(
        scores.values(),
        default=0.0
    )

    if maximum <= 0:

        return {
            key: 0.0
            for key in scores
        }

    return {
        key: value / maximum
        for key, value in scores.items()
    }


class BM25Ranker:

    def __init__(
        self,
        reports,
        k1=1.5,
        b=0.75
    ):

        self.k1 = k1
        self.b = b

        self.documents = {
            report.id: tokenize(report.text)
            for report in reports
        }

        self.document_count = len(
            self.documents
        )

        self.document_lengths = {
            report_id: len(tokens)
            for report_id, tokens
            in self.documents.items()
        }

        self.average_length = (
            sum(self.document_lengths.values())
            / self.document_count
            if self.document_count
            else 0.0
        )

        self.term_frequencies = {
            report_id: Counter(tokens)
            for report_id, tokens
            in self.documents.items()
        }

        self.document_frequencies = Counter()

        for tokens in self.documents.values():

            self.document_frequencies.update(
                set(tokens)
            )

    def idf(self, term):

        frequency = (
            self.document_frequencies[term]
        )

        return math.log(
            1
            + (
                self.document_count
                - frequency
                + 0.5
            )
            / (frequency + 0.5)
        )

    def score(self, question, report_id):

        if report_id not in self.documents:
            return 0.0

        if not self.average_length:
            return 0.0

        query_tokens = set(
            tokenize(question)
        )

        frequencies = self.term_frequencies[
            report_id
        ]

        document_length = (
            self.document_lengths[report_id]
        )

        score = 0.0

        for term in sorted(query_tokens):

            frequency = frequencies[term]

            if not frequency:
                continue

            numerator = (
                frequency * (self.k1 + 1)
            )

            denominator = (
                frequency
                + self.k1 * (
                    1 - self.b
                    + self.b * (
                        document_length
                        / self.average_length
                    )
                )
            )

            score += (
                self.idf(term)
                * numerator
                / denominator
            )

        return score

    def score_candidates(
        self,
        question,
        candidate_ids
    ):

        return {
            report_id: self.score(
                question,
                report_id
            )
            for report_id in candidate_ids
        }


class SeedAwareReportRanker:

    def __init__(
        self,
        reports,
        graph_weight=0.50,
        lexical_weight=0.30,
        coverage_weight=0.20
    ):

        weights = [
            graph_weight,
            lexical_weight,
            coverage_weight
        ]

        if any(weight < 0 for weight in weights):

            raise ValueError(
                "Ranking weights must be non-negative."
            )

        if not math.isclose(sum(weights), 1.0):

            raise ValueError(
                "Ranking weights must sum to 1."
            )

        self.graph_weight = graph_weight

        self.lexical_weight = lexical_weight

        self.coverage_weight = coverage_weight

        self.bm25 = BM25Ranker(reports)

    def rank(
        self,
        question,
        graph_scores,
        report_seed_support,
        seed_entities,
        k
    ):

        candidate_ids = sorted(
            graph_scores
        )

        normalized_graph_scores = (
            normalize_scores(graph_scores)
        )

        lexical_scores = (
            self.bm25.score_candidates(
                question,
                candidate_ids
            )
        )

        normalized_lexical_scores = (
            normalize_scores(lexical_scores)
        )

        selected_ids = []

        covered_seeds = set()

        all_seeds = set(seed_entities)

        ranking_trace = []

        final_scores = {}

        remaining = set(candidate_ids)

        while remaining and len(selected_ids) < k:

            iteration_scores = {}

            iteration_details = {}

            for report_id in sorted(remaining):

                support = report_seed_support.get(
                    report_id,
                    {}
                )

                # Direct support has priority.
                # Distant graph evidence still
                # contributes to graph relevance.
                supported_seeds = {
                    seed
                    for seed, value in support.items()
                    if value >= 0.8
                    and seed in all_seeds
                }

                new_seeds = (
                    supported_seeds
                    - covered_seeds
                )

                coverage_score = (
                    len(new_seeds) / len(all_seeds)
                    if all_seeds
                    else 0.0
                )

                graph_score = (
                    normalized_graph_scores[
                        report_id
                    ]
                )

                lexical_score = (
                    normalized_lexical_scores[
                        report_id
                    ]
                )

                combined_score = (
                    self.graph_weight * graph_score
                    + self.lexical_weight * lexical_score
                    + self.coverage_weight * coverage_score
                )

                iteration_scores[report_id] = (
                    combined_score
                )

                iteration_details[report_id] = {
                    "graph_score": graph_score,

                    "lexical_score": lexical_score,

                    "coverage_score": coverage_score,

                    "combined_score": combined_score,

                    "supported_seeds":
                        sorted(supported_seeds),

                    "new_seeds":
                        sorted(new_seeds)
                }

            best_id = sorted(
                remaining,
                key=lambda report_id: (
                    -iteration_scores[report_id],
                    report_id
                )
            )[0]

            selected_ids.append(best_id)

            remaining.remove(best_id)

            best_details = iteration_details[
                best_id
            ]

            covered_seeds.update(
                best_details["supported_seeds"]
            )

            final_scores[best_id] = (
                iteration_scores[best_id]
            )

            ranking_trace.append({
                "iteration": len(selected_ids),

                "selected_report_id": best_id,

                "selected_score":
                    iteration_scores[best_id],

                "covered_seeds":
                    sorted(covered_seeds),

                "candidate_scores":
                    iteration_details
            })

        return {
            "selected_report_ids": selected_ids,

            "final_scores": final_scores,

            "lexical_scores": lexical_scores,

            "normalized_graph_scores":
                normalized_graph_scores,

            "normalized_lexical_scores":
                normalized_lexical_scores,

            "covered_seeds":
                sorted(covered_seeds),

            "seed_coverage": (
                len(covered_seeds) / len(all_seeds)
                if all_seeds
                else None
            ),

            "ranking_trace": ranking_trace
        }
