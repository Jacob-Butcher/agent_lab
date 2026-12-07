import math

import pytest

from agentlab.core.models import Retrieved
from agentlab.eval.run import (
    is_relevant,
    mrr_at,
    ndcg_at,
    page_from_heading,
    recall_at,
)


def _row(doc_id="d", page=1, index=0):
    return Retrieved(doc_id, index, "T", f"第 {page} 页", "content", 0.5)


def test_page_parsing_and_relevance():
    assert page_from_heading("第 3 页") == 3
    assert page_from_heading("幻灯片 12") == 12
    assert page_from_heading("") is None
    relevant = [{"doc_id": "d", "page": 2}]
    assert is_relevant(_row("d", 2), relevant)
    assert not is_relevant(_row("d", 3), relevant)
    assert is_relevant(_row("d", 9), [{"doc_id": "d", "page": 0}])


def test_recall_mrr_ndcg():
    hits = [False, True, False, True]
    assert recall_at(hits, 1) == 0.0
    assert recall_at(hits, 2) == 1.0
    assert recall_at(hits, 5) == 1.0
    assert mrr_at(hits, 10) == pytest.approx(0.5)
    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    ideal = 1.0 + 1.0 / math.log2(3)
    assert ndcg_at(hits, 10) == pytest.approx(dcg / ideal)
    assert ndcg_at(hits, 10, ideal_count=2) == pytest.approx(dcg / ideal)
    assert ndcg_at([True], 10, ideal_count=1) == pytest.approx(1.0)
    assert ndcg_at([True, True, True], 10, ideal_count=1) <= 1.0
    assert ndcg_at([False, False], 10) == 0.0
