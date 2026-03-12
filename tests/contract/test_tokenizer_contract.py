from src.data.tokenizer import GraphemeTokenizer


def test_tokenizer_normalizes_to_lowercase_graphemes() -> None:
    tokenizer = GraphemeTokenizer()

    assert tokenizer.normalize("  Hello,\tWORLD!!  ") == "hello world"


def test_tokenizer_round_trips_normalized_text() -> None:
    tokenizer = GraphemeTokenizer()

    encoded = tokenizer.encode("Factorized Sharing")

    assert tokenizer.decode(encoded) == "factorized sharing"
