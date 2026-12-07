
from time import perf_counter

from src.graph_retriever_v3 import GraphRetrieverV3
from src.llm import get_llm, get_text
from src.classic_rag import ANSWER_PROMPT


class GraphRAGV2:

    def __init__(
        self,
        reports,
        k=2,
        max_depth=3,
        graph_weight=0.70,
        lexical_weight=0.30,
        coverage_weight=0.0,
        *,
        graph_path=None
    ):

        self.k = k
        self.max_depth = max_depth

        self.llm = get_llm()

        self.retriever = GraphRetrieverV3(
            reports=reports,
            k=k,
            max_depth=max_depth,
            graph_weight=graph_weight,
            lexical_weight=lexical_weight,
            coverage_weight=coverage_weight,
            graph_path=graph_path
        )

        self.graph_weight = graph_weight
        self.lexical_weight = lexical_weight
        self.coverage_weight = coverage_weight

        self.graph_build_time = (
            self.retriever.metadata.get(
                "build_time_seconds",
                0.0
            )
        )

        self.ranker_indexing_time = (
            self.retriever.ranker_indexing_time
        )

        self.indexing_time = (
            self.graph_build_time
            + self.ranker_indexing_time
        )

    def retrieve(self, question):

        return self.retriever.retrieve(question)

    @staticmethod
    def build_context(reports):

        return "\n\n".join(
            f"[{report.id}]\n{report.text}"
            for report in reports
        )

    def answer(self, question):

        total_start = perf_counter()

        # 1. Retrieval
        retrieval_start = perf_counter()

        retrieval_result = self.retrieve(
            question
        )

        retrieval_time = (
            perf_counter() - retrieval_start
        )

        reports = retrieval_result["reports"]

        # 2. Context construction
        context_start = perf_counter()

        context = self.build_context(reports)

        context_time = (
            perf_counter() - context_start
        )

        # 3. Prompt construction
        messages = ANSWER_PROMPT.format_messages(
            context=context,
            question=question
        )

        # 4. LLM generation
        generation_start = perf_counter()

        response = self.llm.invoke(messages)

        answer_text = get_text(response)

        generation_time = (
            perf_counter() - generation_start
        )

        total_time = (
            perf_counter() - total_start
        )

        # 5. Return complete experiment data
        return {
            "system": "GraphRAG V2",

            "retrieval_version": "V2.3-Graph-BM25",

            "question": question,

            "answer": answer_text,

            "seed_entities":
                retrieval_result["seed_entities"],

            "seed_matches":
                retrieval_result["seed_matches"],

            "retrieved_report_ids": [
                report.id
                for report in reports
            ],

            "retrieved_document_count":
                len(reports),

            "candidate_report_count":
                retrieval_result[
                    "candidate_report_count"
                ],

            "report_scores":
                retrieval_result["report_scores"],

            "report_seed_support":
                retrieval_result[
                    "report_seed_support"
                ],

            "lexical_scores":
                retrieval_result["lexical_scores"],

            "final_scores":
                retrieval_result["final_scores"],

            "covered_seeds":
                retrieval_result["covered_seeds"],

            "seed_coverage":
                retrieval_result["seed_coverage"],

            "retrieved_edges":
                retrieval_result["retrieved_edges"],

            "ranking_trace":
                retrieval_result["ranking_trace"],

            "context": context,

            "context_characters": len(context),

            "ranking_config": {
                "graph_weight":
                    self.graph_weight,

                "lexical_weight":
                    self.lexical_weight,

                "coverage_weight":
                    self.coverage_weight,

                "k": self.k,

                "max_depth": self.max_depth
            },

            "indexing_time_seconds":
                self.indexing_time,

            "graph_build_time_seconds":
                self.graph_build_time,

            "ranker_indexing_time_seconds":
                self.ranker_indexing_time,

            "graph_loading_time_seconds":
                self.retriever.loading_time,

            "retrieval_time_seconds":
                retrieval_time,

            "candidate_retrieval_time_seconds":
                retrieval_result[
                    "candidate_retrieval_time_seconds"
                ],

            "ranking_time_seconds":
                retrieval_result[
                    "ranking_time_seconds"
                ],

            "context_construction_time_seconds":
                context_time,

            "generation_time_seconds":
                generation_time,

            "total_time_seconds":
                total_time,

            "usage_metadata":
                getattr(
                    response,
                    "usage_metadata",
                    None
                )
        }
