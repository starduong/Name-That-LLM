from src.features import textops
from src.features.stylometry import FUNCTION_WORDS, stylometric_features

TEXT = "It’s “quite” simple — really. Then again… maybe not!"


def test_text_transforms():
    assert textops.ascii_punct(TEXT) == 'It\'s "quite" simple - really. Then again... maybe not!'
    assert textops.lowercase("AbC") == "abc"
    assert textops.strip_punct("a, b! c") == "a b c"
    assert textops.first_n_words(3)("one two three four") == "one two three"
    shuffled = textops.shuffle_words(seed=1)(TEXT)
    assert sorted(shuffled.split()) == sorted(TEXT.split())
    assert shuffled == textops.shuffle_words(seed=1)(TEXT)  # tất định


def test_stylometric_features():
    X = stylometric_features([TEXT, "plain text without fancy punctuation at all"])
    assert len(X) == 2 and X.notna().all().all()
    assert X.loc[0, "em_dash"] > 0 and X.loc[1, "em_dash"] == 0
    assert len(FUNCTION_WORDS) == len(set(FUNCTION_WORDS)) > 100
