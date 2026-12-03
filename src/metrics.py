
def precision_at_k(retrieved_ids, relevant_ids, k=2):

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    true_positives = len(retrieved & relevant)

    return true_positives / k


def recall_at_k(retrieved_ids, relevant_ids, k=2):

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    if not relevant:
        return None

    true_positives = len(retrieved & relevant)

    return true_positives / len(relevant)


def f1_score(precision, recall):

    if precision is None or recall is None:
        return None

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def reciprocal_rank(retrieved_ids, relevant_ids, k=2):

    relevant = set(relevant_ids)

    if not relevant:
        return None

    for rank, report_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):

        if report_id in relevant:
            return 1.0 / rank

    return 0.0


def hit_at_k(retrieved_ids, relevant_ids, k=2):

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    if not relevant:
        return None

    return int(bool(retrieved & relevant))


def evaluate_retrieval(
    retrieved_ids,
    relevant_ids,
    k=2
):

    precision = precision_at_k(
        retrieved_ids,
        relevant_ids,
        k
    )

    recall = recall_at_k(
        retrieved_ids,
        relevant_ids,
        k
    )

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "f1_score": f1_score(
            precision,
            recall
        ),
        "reciprocal_rank": reciprocal_rank(
            retrieved_ids,
            relevant_ids,
            k
        ),
        "hit_at_k": hit_at_k(
            retrieved_ids,
            relevant_ids,
            k
        )
    }


def mean_metric(values):

    valid_values = [
        value
        for value in values
        if value is not None
    ]

    if not valid_values:
        return None

    return sum(valid_values) / len(valid_values)
