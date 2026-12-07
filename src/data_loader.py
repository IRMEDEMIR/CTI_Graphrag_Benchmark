
import json

from pathlib import Path

from pydantic import BaseModel, Field
from langchain_core.documents import Document

from src.config import PROJECT_ROOT


class CTIReport(BaseModel):

    id: str
    title: str
    date: str
    source: str
    text: str

    # Source provenance metadata
    source_url: str | None = None
    accessed_at: str | None = None
    source_type: str | None = None
    source_document_id: str | None = None
    content_sha256: str | None = None

    entities: list[dict] = Field(
        default_factory=list
    )

    relations: list[dict] = Field(
        default_factory=list
    )


def load_reports(
    reports_path: str | Path | None = None
) -> list[CTIReport]:

    if reports_path is None:

        reports_path = (
            PROJECT_ROOT
            / "data"
            / "raw"
            / "cti_reports.json"
        )

    reports_path = Path(reports_path)

    if not reports_path.is_file():

        raise FileNotFoundError(
            f"CTI dataset not found: {reports_path}"
        )

    with open(
        reports_path,
        "r",
        encoding="utf-8"
    ) as file:

        raw_data = json.load(file)

    if not isinstance(raw_data, list):

        raise ValueError(
            "CTI dataset must be a JSON array."
        )

    reports = [
        CTIReport.model_validate(item)
        for item in raw_data
    ]

    if not reports:

        raise ValueError(
            "CTI veri seti boş."
        )

    report_ids = [
        report.id for report in reports
    ]

    if len(report_ids) != len(set(report_ids)):

        raise ValueError(
            "Rapor ID'leri benzersiz olmalıdır."
        )

    for report in reports:

        if not report.id.strip():

            raise ValueError(
                "Report ID cannot be empty."
            )

        if not report.text.strip():

            raise ValueError(
                f"Empty report text: {report.id}"
            )

    return reports


def reports_to_documents(
    reports: list[CTIReport]
) -> list[Document]:

    documents = []

    for report in reports:

        metadata = {
            "report_id": report.id,
            "title": report.title,
            "date": report.date,
            "source": report.source
        }

        optional_metadata = {
            "source_url": report.source_url,
            "accessed_at": report.accessed_at,
            "source_type": report.source_type,
            "source_document_id":
                report.source_document_id,
            "content_sha256":
                report.content_sha256
        }

        metadata.update({
            key: value
            for key, value in optional_metadata.items()
            if value is not None
        })

        documents.append(
            Document(
                page_content=report.text,
                metadata=metadata
            )
        )

    return documents
