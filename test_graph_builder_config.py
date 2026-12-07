import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from src.dataset_config import get_dataset_config
from src.data_loader import load_reports
from src.graph_builder import GraphBuilder, Triplet
from src.graph_builder_v2 import GraphBuilderV2


def main():
    reports = load_reports(get_dataset_config("pilot").reports_path)
    report = reports[0]
    with TemporaryDirectory() as folder:
        v1 = Path(folder) / "graph_v1.json"
        v2 = Path(folder) / "graph_v2.json"
        with patch("src.graph_builder.get_llm") as mock_llm:
            builder = GraphBuilder()
            builder.add_triplet(Triplet(subject="APT29", subject_type="Threat Actor", predicate="EXPLOITS", object="CVE-2023-23397", object_type="Vulnerability", evidence=report.text), report)
            builder.save(v1, overwrite=False)
            mock_llm.return_value.invoke.assert_not_called()
        original = v1.read_bytes()
        enriched = GraphBuilderV2(baseline_path=v1)
        enriched.build(reports)
        enriched.save(reports, v2, overwrite=False)
        data = json.loads(v2.read_text(encoding="utf-8"))
        assert data["metadata"]["document_node_count"] == len(reports)
        assert data["metadata"]["semantic_edge_count"] == 1
        assert v1.read_bytes() == original
        for save in (lambda: builder.save(v1, overwrite=False), lambda: enriched.save(reports, v2, overwrite=False)):
            try:
                save()
            except FileExistsError:
                pass
            else:
                raise AssertionError("Overwrite was not blocked")
        print("Custom graph paths: PASSED")
        print("V2 baseline loading: PASSED")
        print("Overwrite protection: PASSED")
        print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
