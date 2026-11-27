import pytest

from src.cmi import cmi_bucket, cmi_from_tags, is_language_independent


def test_independent_tokens():
    for t in ["<user>", "<url>", "<num>", ":face_with_tears_of_joy:", "!!", "?"]:
        assert is_language_independent(t)
    assert not is_language_independent("bhai")


def test_monolingual_is_zero():
    assert cmi_from_tags(["HI", "HI", "HI"], [False] * 3) == 0


def test_all_independent_is_zero():
    assert cmi_from_tags(["UNIV", "UNIV"], [True, True]) == 0


def test_mixed():
    # 2 HI, 1 EN, 1 independent: n=4, u=1 -> 100 * (1 - 2/3)
    assert cmi_from_tags(["HI", "EN", "HI", "UNIV"], [False, False, False, True]) == pytest.approx(100 / 3)
    # perfectly balanced: 50
    assert cmi_from_tags(["HI", "EN"], [False, False]) == pytest.approx(50)


def test_buckets():
    assert [cmi_bucket(x) for x in [0, 10, 10.1, 30, 30.1, 50]] == ["low", "low", "medium", "medium", "high", "high"]
