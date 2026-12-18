"""Regression fixtures for #694: a query and its exact polarity reversal
(e.g. "withhold the medication" vs. "administer the medication") can sit at
a cosine similarity high enough to clear the default ``similarity_threshold``
even though the two questions mean the opposite thing.

These fixtures hand-craft embeddings at a chosen cosine similarity instead of
depending on a real embedding model or an external corpus, so the failure
mode can be locked in deterministically. They cover the two evaluators that
only look at embedding/search distance and have no notion of negation:
``SearchDistanceEvaluation`` (the default evaluator wired by
``gptcache.adapter.api``'s init helper) and ``NumpyNormEvaluation``.
"""
import math

import numpy as np

from gptcache.config import Config
from gptcache.similarity_evaluation import NumpyNormEvaluation, SearchDistanceEvaluation

# A polarity reversal that still reads as a near-paraphrase to a cosine
# metric: same entities and most tokens, opposite instruction. This fixture
# fixes the cosine similarity between the two questions' embeddings directly,
# rather than deriving it from an embedding model, since the model choice is
# not what's under test here.
POLARITY_REVERSAL_COSINE = 0.96

# A pair with a cosine similarity low enough that it should not be treated as
# a cache hit even under a loose threshold, included so these fixtures also
# fail loudly if a future fix makes everything score as dissimilar.
UNRELATED_COSINE = 0.1


def _unit_vectors_at_cosine(cosine: float):
    """Build two 2D unit vectors with the given cosine similarity."""
    src = np.array([1.0, 0.0])
    theta = math.acos(cosine)
    cache = np.array([math.cos(theta), math.sin(theta)])
    return src, cache


def _default_rank_threshold(evaluation) -> float:
    """Reproduce gptcache.adapter.adapter's rank_threshold computation for
    the default Config(), so these fixtures track the real cache decision
    instead of a hardcoded number that could drift from the default."""
    min_rank, max_rank = evaluation.range()
    similarity_threshold = Config().similarity_threshold
    return (max_rank - min_rank) * similarity_threshold


def test_search_distance_evaluation_accepts_polarity_reversal_as_cache_hit():
    """SearchDistanceEvaluation (the default evaluator) has no notion of
    negation: a polarity-reversed question pair at cosine ~0.96 clears the
    default similarity_threshold and would be served as a cache hit."""
    evaluation = SearchDistanceEvaluation()
    rank_threshold = _default_rank_threshold(evaluation)

    # For unit vectors, squared L2 distance == 2 - 2*cosine; this is exactly
    # the "search_result" distance an L2-based ANN index returns for
    # normalized embeddings.
    distance = 2 - 2 * POLARITY_REVERSAL_COSINE
    score = evaluation.evaluation({}, {"search_result": (distance, None)})

    assert score > rank_threshold, (
        f"expected the polarity-reversal pair (cosine={POLARITY_REVERSAL_COSINE}) "
        f"to score above the default rank_threshold ({rank_threshold}); "
        f"got {score}. If this assertion starts failing, the polarity gap "
        f"this evaluator has no way to detect may have been closed."
    )


def test_search_distance_evaluation_rejects_unrelated_pair():
    """Sanity check: an unrelated pair at low cosine similarity stays below
    the default threshold, so the fixture above is measuring the polarity
    gap specifically, not a threshold that accepts everything."""
    evaluation = SearchDistanceEvaluation()
    rank_threshold = _default_rank_threshold(evaluation)

    distance = 2 - 2 * UNRELATED_COSINE
    score = evaluation.evaluation({}, {"search_result": (distance, None)})

    assert score < rank_threshold, (
        f"expected the unrelated pair (cosine={UNRELATED_COSINE}) to score "
        f"below the default rank_threshold ({rank_threshold}); got {score}"
    )


def test_numpy_norm_evaluation_accepts_polarity_reversal_as_cache_hit():
    """NumpyNormEvaluation has the same blind spot when operating directly
    on embeddings: the polarity-reversed pair clears the default threshold
    here too."""
    evaluation = NumpyNormEvaluation(enable_normal=True)
    rank_threshold = _default_rank_threshold(evaluation)

    src, cache = _unit_vectors_at_cosine(POLARITY_REVERSAL_COSINE)
    score = evaluation.evaluation({"embedding": src}, {"embedding": cache})

    assert score > rank_threshold, (
        f"expected the polarity-reversal pair (cosine={POLARITY_REVERSAL_COSINE}) "
        f"to score above the default rank_threshold ({rank_threshold}); "
        f"got {score}"
    )


def test_numpy_norm_evaluation_rejects_unrelated_pair():
    evaluation = NumpyNormEvaluation(enable_normal=True)
    rank_threshold = _default_rank_threshold(evaluation)

    src, cache = _unit_vectors_at_cosine(UNRELATED_COSINE)
    score = evaluation.evaluation({"embedding": src}, {"embedding": cache})

    assert score < rank_threshold, (
        f"expected the unrelated pair (cosine={UNRELATED_COSINE}) to score "
        f"below the default rank_threshold ({rank_threshold}); got {score}"
    )
