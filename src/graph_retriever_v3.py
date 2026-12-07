
from time import perf_counter

from src.graph_retriever_v2 import GraphRetrieverV2

from src.report_ranker import SeedAwareReportRanker


class GraphRetrieverV3:

    def __init__(
        self,
        reports,
        max_depth=3,
        k=2,
        graph_weight=0.50,
        lexical_weight=0.30,
        coverage_weight=0.20,
        *,
        graph_path=None
    ):

        reports = list(reports)

        if not reports:

            raise ValueError(
                "Reports cannot be empty."
            )

        if k <= 0 or max_depth <= 0:

            raise ValueError(
                "k and max_depth must be positive."
            )

        start = perf_counter()

        self.k = k

        self.max_depth = max_depth

        self.reports = {
            report.id: report
            for report in reports
        }

        # Retrieve all graph candidates before
        # applying the final Top-K ranking.
        self.candidate_retriever = GraphRetrieverV2(
            reports=reports,
            max_depth=max_depth,
            k=len(reports),
            graph_path=graph_path
        )

        self.graph = (
            self.candidate_retriever.graph
        )

        self.metadata = (
            self.candidate_retriever.metadata
        )

        ranker_start = perf_counter()

        self.ranker = SeedAwareReportRanker(
            reports=reports,
            graph_weight=graph_weight,
            lexical_weight=lexical_weight,
            coverage_weight=coverage_weight
        )

        self.ranker_indexing_time = (
            perf_counter() - ranker_start
        )

        self.loading_time = (
            perf_counter() - start
        )

    def find_seed_entities(self, question):

        return (
            self.candidate_retriever
            .find_seed_entities(question)
        )

    def retrieve(self, question):

        candidate_start = perf_counter()

        candidate_result = (
            self.candidate_retriever.retrieve(
                question
            )
        )

        candidate_time = (
            perf_counter() - candidate_start
        )

        ranking_start = perf_counter()

        ranking_result = self.ranker.rank(
            question=question,

            graph_scores=candidate_result[
                "report_scores"
            ],

            report_seed_support=candidate_result[
                "report_seed_support"
            ],

            seed_entities=candidate_result[
                "seed_entities"
            ],

            k=self.k
        )

        ranking_time = (
            perf_counter() - ranking_start
        )

        selected_ids = ranking_result[
            "selected_report_ids"
        ]

        selected_reports = [
            self.reports[report_id]
            for report_id in selected_ids
        ]

        selected_edges = [
            edge
            for edge in candidate_result[
                "retrieved_edges"
            ]
            if edge["source_id"] in selected_ids
        ]

        return {
            "seed_entities":
                candidate_result["seed_entities"],

            "seed_matches":
                candidate_result["seed_matches"],

            "reports":
                selected_reports,

            "report_scores":
                candidate_result["report_scores"],

            "report_seed_support":
                candidate_result["report_seed_support"],

            "retrieved_edges":
                selected_edges,

            "candidate_report_count":
                candidate_result["candidate_report_count"],

            "final_scores":
                ranking_result["final_scores"],

            "lexical_scores":
                ranking_result["lexical_scores"],

            "normalized_graph_scores":
                ranking_result["normalized_graph_scores"],

            "normalized_lexical_scores":
                ranking_result["normalized_lexical_scores"],

            "covered_seeds":
                ranking_result["covered_seeds"],

            "seed_coverage":
                ranking_result["seed_coverage"],

            "ranking_trace":
                ranking_result["ranking_trace"],

            "candidate_retrieval_time_seconds":
                candidate_time,

            "ranking_time_seconds":
                ranking_time
        }
