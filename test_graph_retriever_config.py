import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import networkx as nx
from src.graph_retriever import GraphRetriever
from src.graph_retriever_v2 import GraphRetrieverV2
from src.graph_retriever_v3 import GraphRetrieverV3
from src.graph_rag import GraphRAG
from src.graph_rag_v2 import GraphRAGV2


def main():
    report = SimpleNamespace(id="CTI-999", text="ExampleActor targets ExampleSoftware.")
    reports = [report]
    question = "What does ExampleActor target?"
    with TemporaryDirectory() as directory:
        v1 = Path(directory) / "v1.json"
        v2 = Path(directory) / "v2.json"
        graph = nx.MultiDiGraph()
        graph.add_node("ExampleActor", node_type="entity")
        graph.add_node("ExampleSoftware", node_type="entity")
        graph.add_edge("ExampleActor", "ExampleSoftware", relation="TARGETS",
                       source_id=report.id, evidence=report.text)
        def save(path):
            path.write_text(json.dumps({"graph": nx.node_link_data(graph, edges="edges"),
                                        "metadata": {"build_time_seconds": 0.0}}), encoding="utf-8")
        save(v1)
        graph.add_node("report::CTI-999", node_type="document")
        graph.add_edge("report::CTI-999", "ExampleActor", relation="MENTIONS",
                       source_id=report.id, evidence=report.text)
        save(v2)
        for cls, path in [(GraphRetriever, v1), (GraphRetrieverV2, v2), (GraphRetrieverV3, v2)]:
            result = cls(reports, graph_path=path).retrieve(question)
            assert [r.id for r in result["reports"]] == [report.id]
        print("Custom graph paths: PASSED")
        with patch("src.graph_rag.get_llm"), patch("src.graph_rag_v2.get_llm"):
            for cls, path in [(GraphRAG, v1), (GraphRAGV2, v2)]:
                rag = cls(reports, graph_path=path)
                assert [r.id for r in rag.retriever.retrieve(question)["reports"]] == [report.id]
        print("GraphRAG path propagation: PASSED")
        for cls, path in [(GraphRetriever, v1), (GraphRetrieverV2, v2)]:
            try:
                cls([SimpleNamespace(id=report.id, text="Different evidence")], graph_path=path)
            except ValueError:
                pass
            else:
                raise AssertionError("Expected graph/report mismatch")
        print("Graph/report mismatch protection: PASSED")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
