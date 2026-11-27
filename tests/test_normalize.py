import json

from src.normalize import Normalizer, load_spelling_map, normalize, transliterate


def n(text):
    return normalize(text, use_spelling_map=False)


def test_lowercase_and_nfkc():
    assert n("BHAI Kya") == "bhai kya"
    assert n("ｆｕｌｌwidth") == "fullwidth"  # NFKC folds full-width letters


def test_placeholders():
    assert n("dekh https://x.com/a?b=1 @rahul_99 ne 500 rs diye") == "dekh <url> <user> ne <num> rs diye"
    assert n("www.example.com") == "<url>"


def test_hashtag_keeps_word():
    assert n("#BoycottBollywood now") == "boycottbollywood now"


def test_repeat_collapse():
    assert n("bhaiiiii nooooo") == "bhaii noo"
    assert n("good") == "good"  # exactly 2 repeats are kept


def test_emoji_to_tag():
    assert n("lol 😂") == "lol :face_with_tears_of_joy:"
    assert n("😂😂😂😂") == ":face_with_tears_of_joy: :face_with_tears_of_joy:"


def test_profanity_kept():
    assert n("CHUTIYA hai tu") == "chutiya hai tu"


def test_devanagari_transliterated():
    assert transliterate("जय मोदीराज") == "jay modiraj"
    # long aa becomes a single 'a' (simplification: "kya" is right, "baat" becomes "bat")
    assert n("क्या बात है") == "kya bat hai"
    assert n("नहीं") == "nahin"


def test_idempotent():
    s = "Bhaiii @x dekho 😂 https://a.b #Tag 123"
    assert n(n(s)) == n(s)


def test_non_string():
    assert normalize(None) == ""


def test_spelling_map(tmp_path):
    p = tmp_path / "map.json"
    p.write_text(json.dumps({"bhut": "bahut", "nhi": "nahi"}))
    mapping = load_spelling_map(str(p))
    assert normalize("bhut accha nhi", spelling_map=mapping) == "bahut accha nahi"
    assert normalize("bhutan", spelling_map=mapping) == "bhutan"  # whole words only
    assert normalize("bhut", use_spelling_map=False, spelling_map=mapping) == "bhut"


def test_normalizer_freezes_map():
    norm = Normalizer({"nhi": "nahi"})
    assert norm("NHI yaar") == "nahi yaar"
