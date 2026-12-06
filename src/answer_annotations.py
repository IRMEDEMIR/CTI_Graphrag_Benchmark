
# Semantic annotations for Baseline V1 only.
# Based on inspection of the recorded answers.
# Not independently validated.

FACT_COVERAGE_OVERRIDES = {
    "Classic RAG": {
        "Q008": 1 / 2,
        "Q009": 1 / 2,
        "Q010": 2 / 3
    },
    "GraphRAG": {
        "Q005": 0.0,
        "Q010": 0.0,
        "Q013": 0.0
    }
}


# Responses containing no substantive factual claim.

NO_FACTUAL_CLAIMS = {
    "Classic RAG": {
        "Q017",
        "Q018",
        "Q019",
        "Q020"
    },
    "GraphRAG": {
        "Q005",
        "Q010",
        "Q013",
        "Q017",
        "Q018",
        "Q019"
    }
}


# Citation accuracy uses direct factual support.

CITATION_ACCURACY_OVERRIDES = {
    "Classic RAG": {
        "Q004": 0.5
    },
    "GraphRAG": {
        "Q004": 0.5
    }
}


def get_semantic_annotations(result):

    system = result["system"]
    question_id = result["question_id"]
    answerable = result["answerable"]

    if system not in FACT_COVERAGE_OVERRIDES:
        raise ValueError(
            f"Unknown system: {system}"
        )

    has_factual_claims = (
        question_id not in
        NO_FACTUAL_CLAIMS[system]
    )

    fact_coverage = None

    if answerable:

        fact_coverage = (
            FACT_COVERAGE_OVERRIDES[system]
            .get(question_id, 1.0)
        )

    faithfulness = (
        1.0 if has_factual_claims else None
    )

    citation_accuracy = (
        CITATION_ACCURACY_OVERRIDES[system]
        .get(question_id, 1.0)
        if has_factual_claims
        else None
    )

    return {
        "fact_coverage": fact_coverage,
        "faithfulness": faithfulness,
        "citation_accuracy": citation_accuracy,
        "hallucination": 0,
        "has_factual_claims": has_factual_claims,
        "annotation_method":
            "Preliminary semantic annotation",
        "independent_validation": False
    }
