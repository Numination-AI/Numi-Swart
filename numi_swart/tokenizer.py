"""A dependency-free UTF-8 byte tokenizer."""
class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        return bytes(int(token) % 256 for token in token_ids).decode("utf-8", errors="replace")
