
from time import perf_counter

from src.graph_retriever import GraphRetriever
from src.llm import get_llm, get_text
from src.classic_rag import ANSWER_PROMPT


class GraphRAG:

    def __init__(self, reports, k=2, max_depth=3, *, graph_path=None):

        self.llm = get_llm()

        self.retriever = GraphRetriever(
            reports=reports,
            k=k,
            max_depth=max_depth,
            graph_path=graph_path
        )

        self.indexing_time = self.retriever.metadata.get(
            "build_time_seconds",
            0.0
        )

    def answer(self, question):

        total_start = perf_counter()

        retrieval_start = perf_counter()

        retrieval_result = self.retriever.retrieve(
            question
        )

        retrieval_time = (
            perf_counter() - retrieval_start
        )

        reports = retrieval_result["reports"]

        context = "\n\n".join(
            f"[{report.id}]\n{report.text}"
            for report in reports
        )

        generation_start = perf_counter()

        messages = ANSWER_PROMPT.format_messages(
            context=context,
            question=question
        )

        response = self.llm.invoke(messages)

        answer_text = get_text(response)

        generation_time = (
            perf_counter() - generation_start
        )

        total_time = perf_counter() - total_start

        return {
            "system": "GraphRAG",
            "question": question,
            "answer": answer_text,

            "seed_entities":
                retrieval_result["seed_entities"],

            "retrieved_report_ids": [
                report.id
                for report in reports
            ],

            "retrieved_document_count": len(reports),

            "candidate_report_count":
                retrieval_result[
                    "candidate_report_count"
                ],

            "report_scores":
                retrieval_result["report_scores"],

            "retrieved_edges":
                retrieval_result["retrieved_edges"],

            "context": context,
            "context_characters": len(context),

            "indexing_time_seconds":
                self.indexing_time,

            "graph_loading_time_seconds":
                self.retriever.loading_time,

            "retrieval_time_seconds":
                retrieval_time,

            "generation_time_seconds":
                generation_time,

            "total_time_seconds":
                total_time,

            "usage_metadata":
                getattr(response, "usage_metadata", None)
        }
