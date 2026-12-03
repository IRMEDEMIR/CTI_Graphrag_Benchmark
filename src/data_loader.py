
import json
from pydantic import BaseModel, Field
from langchain_core.documents import Document

from src.config import PROJECT_ROOT


class CTIReport(BaseModel):
    id: str
    title: str
    date: str
    source: str
    text: str

    entities: list[dict] = Field(default_factory=list)
    relations: list[dict] = Field(default_factory=list)


def load_reports() -> list[CTIReport]:
    reports_path = PROJECT_ROOT / "data" / "raw" / "cti_reports.json"

    with open(reports_path, "r", encoding="utf-8") as file:
        raw_data = json.load(file)

    reports = [
        CTIReport.model_validate(item)
        for item in raw_data
    ]

    report_ids = [report.id for report in reports]

    if len(report_ids) != len(set(report_ids)):
        raise ValueError("Rapor ID'leri benzersiz olmalıdır.")

    if not reports:
        raise ValueError("CTI veri seti boş.")

    return reports


def reports_to_documents(
    reports: list[CTIReport]
) -> list[Document]:

    return [
        Document(
            page_content=report.text,
            metadata={
                "report_id": report.id,
                "title": report.title,
                "date": report.date,
                "source": report.source
            }
        )
        for report in reports
    ]
