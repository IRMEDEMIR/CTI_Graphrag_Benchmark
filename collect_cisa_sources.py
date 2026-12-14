
import json
import hashlib
import re
import time
from pathlib import Path
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "benchmark_v2" / "raw_sources"
RAW_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RAW_DIR / "cisa_extracted.json"

BASE_URL = (
    "https://www.cisa.gov/news-events/"
    "cybersecurity-advisories/"
)

SELECTED_IDS = [
    "AA23-320A",
    "AA23-075A",
    "AA24-131A",
    "AA23-352A",
    "AA24-109A",
    "AA23-158A",
    "AA24-060B",
    "AA24-207A",
    "AA20-301A",
    "AA20-352A",
]

HEADERS = {
    "User-Agent": "CTI-Academic-Benchmark/1.0",
    "Accept": "text/html",
}


def fetch_advisory(advisory_id):
    url = BASE_URL + advisory_id.lower()

    response = requests.get(
        url,
        headers=HEADERS,
        timeout=60,
    )

    response.raise_for_status()

    raw_path = RAW_DIR / f"{advisory_id}.html"

    raw_path.write_text(
        response.text,
        encoding="utf-8",
    )

    soup = BeautifulSoup(
        response.text,
        "html.parser",
    )

    main = soup.find("main")

    if main is None:
        raise ValueError("Main content not found")

    title_tag = main.find("h1") or soup.find("h1")

    if title_tag is None:
        raise ValueError("Title not found")

    title = title_tag.get_text(" ", strip=True)

    for tag in main.select(
        "script, style, nav, footer, "
        "button, form, aside"
    ):
        tag.decompose()

    full_text = main.get_text(" ", strip=True)

    if advisory_id.lower() not in full_text.lower():
        raise ValueError(
            "Advisory ID not found in page"
        )

    date_match = re.search(
        r"(?:Release Date|Original Release Date)"
        r"\s*:?\s*"
        r"([A-Za-z]+\s+\d{1,2},\s+\d{4})",
        full_text,
        re.IGNORECASE,
    )

    published = ""

    if date_match:
        published = datetime.strptime(
            date_match.group(1),
            "%B %d, %Y",
        ).date().isoformat()

    
    # Extract overview and defensive sections.
    sections = []
    active = False
    active_level = 0

    heading_names = ["h2", "h3", "h4", "h5"]

    for tag in main.find_all(
        heading_names + ["p", "li"]
    ):
        text = tag.get_text(" ", strip=True)

        if not text:
            continue

        if tag.name in heading_names:
            level = int(tag.name[1])
            heading = text.lower()

            if any(
                keyword in heading
                for keyword in [
                    "summary",
                    "overview",
                    "mitigation",
                    "recommendation",
                    "key findings",
                    "protective measures",
                ]
            ):
                active = True
                active_level = level

            elif active and level <= active_level:
                active = False

            if active:
                sections.append(text)

        elif active:
            if tag.name == "li" and tag.find("p"):
                continue

            sections.append(text)

    text = "\n\n".join(dict.fromkeys(sections))

    if len(text.split()) < 50:
        diagnostic_path = (
            RAW_DIR / f"{advisory_id}_diagnostic.txt"
        )

        diagnostic_path.write_text(
            full_text,
            encoding="utf-8",
        )

        print(
            f"[DIAGNOSTIC] Saved: {diagnostic_path}"
        )

        raise ValueError(
            "Insufficient summary/mitigation text"
        )

    return title, published, text, response.url


def main():
    sources = []
    failed = []

    partial_path = RAW_DIR / "cisa_partial.json"

    if partial_path.exists():
        sources = json.loads(
            partial_path.read_text(encoding="utf-8")
        )

    sources = [
        item for item in sources
        if item["source_document_id"] in SELECTED_IDS
    ]

    completed_ids = {
        item["source_document_id"]
        for item in sources
    }

    print(f"Previously collected: {len(sources)}")

    accessed_at = datetime.now(
        timezone.utc
    ).date().isoformat()

    for number, advisory_id in enumerate(
        SELECTED_IDS, start=231
    ):
        if advisory_id in completed_ids:
            print(f"[SKIP] {advisory_id}")
            continue

        try:
            title, published, text, url = (
                fetch_advisory(advisory_id)
            )

            record = {
                "id": f"CTI-{number}",
                "title": title,
                "date": published,
                "source": "CISA",
                "source_url": url,
                "accessed_at": accessed_at,
                "source_type": "cybersecurity_advisory",
                "source_document_id": advisory_id,
                "text": text,
                "content_sha256": hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest(),
                "entities": [],
                "relations": [],
            }

            sources.append(record)

            print(
                f"[OK] {record['id']} | "
                f"{advisory_id} | "
                f"{title} | "
                f"{len(text.split())} words"
            )

        except Exception as error:
            failed.append(advisory_id)

            print(
                f"[ERROR] {advisory_id}: {error}"
            )

        time.sleep(3)

    print("-" * 60)
    print(f"Extracted sources: {len(sources)}")
    print(f"Failed sources: {len(failed)}")

    sources.sort(key=lambda item: item["id"])
    if failed:
        print("Failed IDs:", failed)

        partial_path = (
            RAW_DIR / "cisa_partial.json"
        )

        partial_path.write_text(
            json.dumps(
                sources,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print(f"Partial output: {partial_path}")

        raise SystemExit(
            "Collection incomplete."
        )

    OUTPUT_PATH.write_text(
        json.dumps(
            sources,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
