import pytest

from numi_swart.tokenizer import ByteBPETokenizer, pre_tokenize


def test_round_trip_code_and_multilingual_unicode():
    tokenizer = ByteBPETokenizer().train(
        ["def hello_world(value): return value + 123\n"] * 4,
        vocab_size=300,
    )
    samples = [
        "def helloWorld(value_2): return value + 123\n",
        "código, 日本語, 🧠",
        "e\u0301 and é are different Unicode sequences",
        "tabs\tand  multiple   spaces\n",
        "HTTPServer camelCase snake_case",
    ]
    for sample in samples:
        assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_pretokenizer_is_lossless_and_splits_code_boundaries():
    text = "HTTPServer helloWorld snake_case 42 +=\n"
    pieces = pre_tokenize(text)
    assert "".join(pieces) == text
    assert "HTTP" in pieces
    assert "Server" in pieces
    assert "hello" in pieces
    assert "World" in pieces


def test_training_is_deterministic():
    corpus = ["def add(a, b): return a + b", "class UserProfile: pass"] * 5
    first = ByteBPETokenizer().train(corpus, vocab_size=320)
    second = ByteBPETokenizer().train(corpus, vocab_size=320)
    assert first.merges == second.merges
    assert first.encode("def add(a, b)") == second.encode("def add(a, b)")


def test_save_load_preserves_encoding_and_special_tokens(tmp_path):
    tokenizer = ByteBPETokenizer(special_tokens=["<|end|>"]).train(
        ["hello hello", "def hello(): pass"] * 4,
        vocab_size=280,
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = ByteBPETokenizer.load(path)
    text = "hello<|end|>"
    assert restored.encode(text, allowed_special={"<|end|>"}) == tokenizer.encode(
        text, allowed_special={"<|end|>"}
    )
    assert restored.decode(
        restored.encode(text, allowed_special={"<|end|>"})
    ) == text


def test_special_tokens_must_be_explicitly_allowed():
    tokenizer = ByteBPETokenizer(special_tokens=["<|end|>"])
    with pytest.raises(ValueError, match="Disallowed special token"):
        tokenizer.encode("stop<|end|>")
    assert tokenizer.decode(
        tokenizer.encode("stop<|end|>", allowed_special={"<|end|>"})
    ) == "stop<|end|>"


def test_invalid_inputs_and_corrupt_files(tmp_path):
    tokenizer = ByteBPETokenizer()
    with pytest.raises(TypeError):
        tokenizer.encode(123)
    with pytest.raises(ValueError):
        tokenizer.decode([999])
    with pytest.raises(TypeError):
        tokenizer.train(["valid", 7], vocab_size=260)
    with pytest.raises(ValueError):
        tokenizer.train(["abc"], vocab_size=255)
    bad = tmp_path / "bad.json"
    bad.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not read tokenizer file"):
        ByteBPETokenizer.load(bad)


def test_v1_tokenizer_files_remain_readable(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(
        '{"format_version":1,"type":"byte-level-bpe","vocab_size":256,"merges":[]}',
        encoding="utf-8",
    )
    assert ByteBPETokenizer.load(path).encode("abc") == [97, 98, 99]
