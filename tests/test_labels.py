from src.labels import FAMILIES, FAMILY_MAP, LABEL2ID, LABELS, N_CLASSES, normalize_label


def test_label_space():
    assert N_CLASSES == len(LABELS) == 18
    assert len(set(LABELS)) == 18
    assert set(FAMILY_MAP) == set(LABELS)
    assert len(FAMILIES) == 6
    assert [LABEL2ID[m] for m in LABELS] == list(range(18))


def test_normalize_label():
    assert normalize_label("claude-opus-4.6") == "claude-opus-4-6"
    assert normalize_label("Claude Opus 4.6") == "claude-opus-4-6"
    for m in LABELS:
        assert normalize_label(m) == m
    assert normalize_label("not-a-model") is None
    assert normalize_label(None) is None
