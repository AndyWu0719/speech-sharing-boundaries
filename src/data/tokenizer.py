import re
import string


class GraphemeTokenizer:
    """Frozen v1 text frontend: lowercase graphemes with apostrophe and space."""

    _special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
    _graphemes = [" "] + list(string.ascii_lowercase) + ["'"]

    def __init__(self) -> None:
        self.tokens = self._special_tokens + self._graphemes
        self.token_to_id = {token: idx for idx, token in enumerate(self.tokens)}
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def normalize(self, text: str) -> str:
        lowered = text.lower()
        graphemes_only = re.sub(r"[^a-z'\s]+", " ", lowered)
        normalized_ws = re.sub(r"\s+", " ", graphemes_only).strip()
        return normalized_ws

    def encode(self, text: str) -> list[int]:
        normalized = self.normalize(text)
        return [self.token_to_id.get(char, self.token_to_id["<unk>"]) for char in normalized]

    def decode(self, token_ids: list[int]) -> str:
        chars = []
        for token_id in token_ids:
            token = self.id_to_token[token_id]
            if token in self._special_tokens:
                continue
            chars.append(token)
        return "".join(chars)
