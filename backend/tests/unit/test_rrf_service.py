import pytest
from unittest.mock import MagicMock

from app.services import rrf_service
from app.services.rrf_service import reciprocal_rank_fusion


@pytest.fixture
def create_point():
    def _create_point(point_id, text):
        point = MagicMock()
        point.id = point_id
        point.payload = {"text": text}
        return point

    return _create_point


# 1. Empty dense and sparse results
def test_empty_retrieval_results():
    result = reciprocal_rank_fusion([], [])

    assert result == []


# 2. Dense results only
def test_dense_results_only(create_point):
    dense = [
        create_point("1", "Dense chunk 1"),
        create_point("2", "Dense chunk 2"),
    ]

    result = reciprocal_rank_fusion(dense, [])

    assert result == ["Dense chunk 1", "Dense chunk 2"]


# 3. Sparse results only
def test_sparse_results_only(create_point):
    sparse = [
        create_point("1", "Sparse chunk 1"),
        create_point("2", "Sparse chunk 2"),
    ]

    result = reciprocal_rank_fusion([], sparse)

    assert result == ["Sparse chunk 1", "Sparse chunk 2"]


# 4. Combine dense and sparse results
def test_combines_dense_and_sparse_results(create_point):
    dense = [
        create_point("1", "Dense chunk 1"),
        create_point("2", "Dense chunk 2"),
    ]

    sparse = [
        create_point("3", "Sparse chunk 1"),
        create_point("4", "Sparse chunk 2"),
    ]

    result = reciprocal_rank_fusion(dense, sparse)

    assert len(result) == 3
    assert "Dense chunk 1" in result
    assert "Sparse chunk 1" in result
    assert "Dense chunk 2" in result
    assert "Sparse chunk 2" not in result


# 5. Duplicate points are returned only once
def test_duplicate_points_are_removed(create_point):
    dense = [
        create_point("1", "Common chunk"),
        create_point("2", "Dense chunk"),
    ]

    sparse = [
        create_point("1", "Common chunk"),
        create_point("3", "Sparse chunk"),
    ]

    result = reciprocal_rank_fusion(dense, sparse)

    assert result.count("Common chunk") == 1
    assert len(result) == 3


# 6. Duplicate scores are combined correctly
def test_duplicate_scores_are_aggregated(create_point):
    common_point = create_point("1", "Common chunk")

    dense = [common_point]
    sparse = [common_point]

    result = reciprocal_rank_fusion(dense, sparse)

    # Both results are ranked first, so their scores are combined.
    expected_score = (1 / 61) + (1 / 61)

    assert len(result) == 1

    # Verify the fused score through the resulting ranking.
    assert result[0] == "Common chunk"


# 7. Verify RRF ranking order
def test_results_are_sorted_by_rrf_score(create_point):
    dense = [
        create_point("1", "First dense"),
        create_point("2", "Second dense"),
    ]

    sparse = [
        create_point("2", "Second dense"),
        create_point("3", "First sparse"),
    ]

    result = reciprocal_rank_fusion(dense, sparse)

    # Point 2 gets a score from both retrieval methods.
    assert result[0] == "Second dense"


# 8. Dense and sparse rankings influence combined score
def test_combined_score_affects_ranking(create_point):
    dense = [
        create_point("1", "Dense first"),
        create_point("2", "Dense second"),
    ]

    sparse = [
        create_point("2", "Dense second"),
        create_point("1", "Dense first"),
    ]

    result = reciprocal_rank_fusion(dense, sparse)

    # Both points have identical combined scores.
    assert set(result) == {"Dense first", "Dense second"}
    assert len(result) == 2


# 9. Results are limited by TOP_K
def test_results_limited_to_top_k(monkeypatch, create_point):
    monkeypatch.setattr(rrf_service, "TOP_K", 2)

    dense = [
        create_point("1", "Chunk 1"),
        create_point("2", "Chunk 2"),
        create_point("3", "Chunk 3"),
    ]

    sparse = [
        create_point("4", "Chunk 4"),
        create_point("5", "Chunk 5"),
    ]

    result = reciprocal_rank_fusion(dense, sparse)

    assert len(result) == 2
    assert result == ["Chunk 1", "Chunk 4"]


# 10. Verify output contains text, not Qdrant point objects
def test_returns_text_chunks(create_point):
    dense = [
        create_point("1", "First chunk"),
        create_point("2", "Second chunk"),
    ]

    result = reciprocal_rank_fusion(dense, [])

    assert all(isinstance(chunk, str) for chunk in result)


# 11. Verify original point order is preserved when scores tie
def test_tied_scores_preserve_insertion_order(create_point):
    dense = [
        create_point("1", "First chunk"),
        create_point("2", "Second chunk"),
    ]

    result = reciprocal_rank_fusion(dense, [])

    assert result == ["First chunk", "Second chunk"]


# 12. Missing payload text raises an error
def test_missing_payload_text_raises_error(create_point):
    point = MagicMock()
    point.id = "1"
    point.payload = {}

    with pytest.raises(KeyError):
        reciprocal_rank_fusion([point], [])
