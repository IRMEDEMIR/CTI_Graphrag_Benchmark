
import json
import hashlib
import time
from pathlib import Path
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "benchmark_v2" / "raw_sources"
RAW_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RAW_DIR / "external_extracted.json"


SOURCES = [
    (
        "CTI-244",
        "Microsoft",
        "",
        "Protect-Identities-and-Secrets",
        "https://learn.microsoft.com/en-us/entra/fundamentals/zero-trust-protect-identities",
    ),
    (
        "CTI-245",
        "Microsoft",
        "",
        "Phishing-Resistant-MFA",
        "https://learn.microsoft.com/en-us/security/zero-trust/sfi/phishing-resistant-mfa",
    ),
    (
        "CTI-247",
        "Google/Mandiant",
        "2020-12-13",
        "SolarWinds-SUNBURST",
        "https://cloud.google.com/blog/topics/threat-intelligence/evasive-attacker-leverages-solarwinds-supply-chain-compromises-with-sunburst-backdoor",
    ),
    (
        "CTI-248",
        "Google/Mandiant",
        "2020-12-24",
        "SUNBURST-Additional-Details",
        "https://cloud.google.com/blog/topics/threat-intelligence/sunburst-additional-technical-details",
    ),
    (
        "CTI-249",
        "CISA/ACSC",
        "2023-06-14",
        "AA23-165A",
        "https://www.cisa.gov/news-events/cybersecurity-advisories/aa23-165a",
    ),
    (
        "CTI-250",
        "Microsoft",
        "2026-01-06",
        "Phishing-Identity-Defense",
        "https://www.microsoft.com/en-us/security/blog/2026/01/06/phishing-actors-exploit-complex-routing-and-misconfigurations-to-spoof-domains/",
    ),
]


HEADERS = {
    "User-Agent": "CTI-Academic-Benchmark/1.0",
    "Accept": "text/html",
}


def fetch_source(record_id, source, date, document_id, url):
    
    raw_path = RAW_DIR / f"{record_id}.html"
    final_url = url

    if raw_path.exists():
        print(f"[CACHE] {record_id}")
        html = raw_path.read_bytes()

    else:
        for attempt in range(3):
            try:
                response = requests.get(
                    url,
                    headers=HEADERS,
                    timeout=60,
                )

                response.raise_for_status()

                html = response.content
                final_url = response.url

                raw_path.write_bytes(html)
                break

            except requests.RequestException as error:
                print(
                    f"[RETRY {attempt + 1}/3] "
                    f"{record_id}: {error}"
                )

                if attempt == 2:
                    raise

                time.sleep(10)

    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("h1")

    if title_tag is None:
        raise ValueError("Title not found")

    title = title_tag.get_text(" ", strip=True)

    candidates = []

    selectors = [
        ".entry-content",
        ".post-content",
        ".article-content",
        ".article-body",
        ".blog-post-content",
        ".wp-block-post-content",
        "article",
        "main",
        '[role="main"]',
    ]

    for selector in selectors:
        candidates.extend(soup.select(selector))

    if not candidates:
        raise ValueError("Article content not found")

    content = max(
        candidates,
        key=lambda tag: len(
            tag.get_text(" ", strip=True).split()
        ),
    )
    for tag in content.select(
        "script, style, nav, footer, "
        "aside, form, button, pre, code, table"
    ):
        tag.decompose()

    paragraphs = []
    active = True

    excluded_sections = [
        "technical annex",
        "indicators of compromise",
        "attack commands",
        "proof of concept",
        "references",
        "acknowledgments",
        "related posts",
    ]

    for tag in content.find_all(
        ["h2", "h3", "h4", "p", "li"]
    ):
        text = tag.get_text(" ", strip=True)

        if not text:
            continue

        if tag.name == "h2":
            active = not any(
                keyword in text.lower()
                for keyword in excluded_sections
            )

        if not active:
            continue

        if tag.name == "li" and tag.find("p"):
            continue

        if len(text.split()) >= 5:
            paragraphs.append(text)

    text = "\n\n".join(
        dict.fromkeys(paragraphs)
    )

    if len(text.split()) < 100:
        diagnostic_path = (
            RAW_DIR / f"{record_id}_diagnostic.txt"
        )

        diagnostic_path.write_text(
            soup.get_text("\n", strip=True),
            encoding="utf-8",
        )

        print(f"[DIAGNOSTIC] {diagnostic_path}")

        raise ValueError("Insufficient article text")
    return {
        "id": record_id,
        "title": title,
        "date": date,
        "source": source,
        "source_url": final_url,
        "accessed_at": datetime.now(
            timezone.utc
        ).date().isoformat(),
        "source_type": "threat_intelligence_article",
        "source_document_id": document_id,
        "text": text,
        "content_sha256": hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest(),
        "entities": [],
        "relations": [],
    }


def save_sources(sources):
    sources.sort(key=lambda item: item["id"])

    temp_path = OUTPUT_PATH.with_suffix(".tmp")

    temp_path.write_text(
        json.dumps(
            sources,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temp_path.replace(OUTPUT_PATH)


def main():
    sources = []
    failed = []

    if OUTPUT_PATH.exists():
        sources = json.loads(
            OUTPUT_PATH.read_text(encoding="utf-8")
        )

    completed_ids = {
        item["id"] for item in sources
    }

    print(f"Previously collected: {len(sources)}")

    for entry in SOURCES:
        record_id = entry[0]

        if record_id in completed_ids:
            print(f"[SKIP] {record_id}")
            continue

        try:
            record = fetch_source(*entry)

            sources.append(record)
            completed_ids.add(record_id)

            save_sources(sources)

            print(
                f"[OK] {record_id} | "
                f"{record['title']} | "
                f"{len(record['text'].split())} words"
            )

        except Exception as error:
            failed.append(record_id)
            print(f"[ERROR] {record_id}: {error}")

        time.sleep(3)

    print("-" * 60)
    print(f"Extracted sources: {len(sources)}")
    print(f"Failed sources: {len(failed)}")
    print(f"Failed IDs: {failed}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
