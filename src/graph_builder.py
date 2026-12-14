
import json
import re
from time import perf_counter, sleep

import networkx as nx
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate

from src.llm import get_llm, get_text
from src.config import PROJECT_ROOT
from pathlib import Path


class Triplet(BaseModel):
    subject: str = Field(min_length=1)
    subject_type: str
    predicate: str = Field(min_length=1)
    object: str = Field(min_length=1)
    object_type: str
    evidence: str = Field(min_length=1)


EXTRACTION_PROMPT = ChatPromptTemplate.from_template("""
You are a Cyber Threat Intelligence knowledge
graph extraction system.

Extract ALL distinct factual relationships
explicitly supported by the provided CTI report.

Entity types:
- Threat Actor
- Vulnerability
- Attack Technique
- Malware
- Software
- Mitigation
- Organization
- Protocol
- Credential
- Attack Mechanism
- Other

Instructions:

1. Extract every distinct factual relationship,
   not just the most prominent relationship.

2. Break complex sentences into atomic facts.

3. Represent each mitigation measure as a
   separate entity.

4. Extract attack mechanisms, affected software,
   credentials, vulnerabilities, techniques,
   and mitigation relationships when supported.

5. Use concise and consistent entity names.

6. Preserve CVE and MITRE ATT&CK identifiers.

7. Use uppercase predicates with underscores.

8. Do not extract duplicate relationships.

9. Do not use external knowledge or invent
   relationships.

10. Evidence must be an exact quotation
    from the report.

11. Return only a valid JSON array.

12. Do not include Markdown or explanations.

Example output:

[
    {{
        "subject": "APT29",
        "subject_type": "Threat Actor",
        "predicate": "EXPLOITS",
        "object": "CVE-2023-23397",
        "object_type": "Vulnerability",
        "evidence": "exact quotation from report"
    }}
]

Report:
{report}

JSON:
""")


def normalize_entity(name: str) -> str:
    name = " ".join(name.strip().split())

    cve = re.search(
        r"\bCVE-\d{4}-\d+\b",
        name,
        re.IGNORECASE
    )

    if cve:
        return cve.group().upper()

    technique = re.search(
        r"\bT\d{4}(?:\.\d{3})?\b",
        name,
        re.IGNORECASE
    )

    if technique:
        return technique.group().upper()

    aliases = {
        "midnight blizzard": "APT29",
        "apt29": "APT29",
        "apt41": "APT41",

        "log4shell": "CVE-2021-44228",

        "forced authentication": "T1187",
        "forced authentication attack": "T1187",
        "forced authentication attacks": "T1187",
        "forced authentication risk": "T1187",
        "forced authentication risks": "T1187",

        "ntlm hash": "ntlm hashes",
        "ntlm hashes": "ntlm hashes",

        "outlook": "microsoft outlook",
        "microsoft outlook": "microsoft outlook",

        "log4j": "apache log4j",
        "apache log4j": "apache log4j"
    }

    return aliases.get(
        name.casefold(),
        name.casefold()
    )


def parse_triplets(text: str) -> list[Triplet]:

    text = text.strip()

    text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text,
        flags=re.IGNORECASE
    ).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = json.loads(text, strict=False)

    if not isinstance(data, list):
        raise ValueError("Expected a JSON array.")

    return [
        Triplet.model_validate(item)
        for item in data
    ]


class GraphBuilder:

    def __init__(self):

        self.llm = get_llm()
        self.graph = nx.MultiDiGraph()
        self.build_time = 0.0
        self.rejected_triplets = []
        self.extraction_errors = []

    def extract_triplets(self, report):

        messages = EXTRACTION_PROMPT.format_messages(
            report=report.text
        )

        max_attempts = 3

        for attempt in range(1, max_attempts + 1):

            try:
                response = self.llm.invoke(messages)

                triplets = parse_triplets(
                    get_text(response)
                )

                return triplets

            except (ValueError, ValidationError) as error:

                print(
                    f"  Attempt {attempt}/{max_attempts} "
                    f"failed: {error}"
                )

                if attempt == max_attempts:
                    raise

                sleep(5)

                messages = EXTRACTION_PROMPT.format_messages(
                    report=report.text
                )

        raise RuntimeError(
            f"Extraction failed for {report.id}"
        )
    def add_triplet(self, triplet, report):

        # Evidence validation
        if triplet.evidence not in report.text:

            self.rejected_triplets.append({
                "report_id": report.id,
                "reason": "Evidence not found in report",
                "triplet": triplet.model_dump()
            })

            return

        subject = normalize_entity(triplet.subject)
        obj = normalize_entity(triplet.object)

        predicate = re.sub(
            r"\s+",
            "_",
            triplet.predicate.strip().upper()
        )

        # Reject empty entities
        if not subject or not obj:

            self.rejected_triplets.append({
                "report_id": report.id,
                "reason": "Empty normalized entity",
                "triplet": triplet.model_dump()
            })

            return

        # Remove self-loops
        if subject == obj:

            self.rejected_triplets.append({
                "report_id": report.id,
                "reason": "Self-loop after normalization",
                "triplet": triplet.model_dump()
            })

            return

        # Remove exact duplicate relationships
        if self.graph.has_edge(subject, obj):

            existing_edges = self.graph.get_edge_data(
                subject,
                obj
            )

            for edge in existing_edges.values():

                if (
                    edge["relation"] == predicate
                    and edge["source_id"] == report.id
                    and edge["evidence"] == triplet.evidence
                ):

                    self.rejected_triplets.append({
                        "report_id": report.id,
                        "reason": "Duplicate relationship",
                        "triplet": triplet.model_dump()
                    })

                    return

        # Add entities
        self.graph.add_node(
            subject,
            entity_type=triplet.subject_type
        )

        self.graph.add_node(
            obj,
            entity_type=triplet.object_type
        )

        # Add relationship
        self.graph.add_edge(
            subject,
            obj,
            relation=predicate,
            source_id=report.id,
            source=report.source,
            evidence=triplet.evidence
        )

    def build(self, reports):

        self.graph.clear()
        self.rejected_triplets.clear()
        self.extraction_errors.clear()

        start = perf_counter()

        for report in reports:

            print(f"Processing {report.id}...")

            try:

                sleep(5)
                triplets = self.extract_triplets(report)

                for triplet in triplets:
                    self.add_triplet(triplet, report)

                print(
                    f"  Extracted triplets: {len(triplets)}"
                )

            except Exception as error:

                self.extraction_errors.append({
                    "report_id": report.id,
                    "error": str(error)
                })

                print(f"  Extraction error: {error}")

        self.build_time = perf_counter() - start

        return self.graph

    def save(self, output_path=None, *, overwrite=True):

        output_path = Path(output_path) if output_path is not None else (
            PROJECT_ROOT / "data" / "processed" / "graph.json"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "graph": nx.node_link_data(
                self.graph,
                edges="edges"
            ),
            "metadata": {
                "node_count": self.graph.number_of_nodes(),
                "edge_count": self.graph.number_of_edges(),
                "build_time_seconds": self.build_time,
                "density": nx.density(self.graph),
                "weakly_connected_components":
                    nx.number_weakly_connected_components(
                        self.graph
                    ),
                "self_loop_count":
                    nx.number_of_selfloops(self.graph),
                "rejected_triplets": self.rejected_triplets,
                "extraction_errors": self.extraction_errors
            }
        }

        with open(
            output_path,
            "w" if overwrite else "x",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False
            )

        return output_path
