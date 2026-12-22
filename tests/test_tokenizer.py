import pytest

from numi_swart.tokenizer import ByteBPETokenizer


def test_byte_tokenizer_round_trip_unicode():
    tokenizer = ByteBPETokenizer()
    text = "Numi-Swart: código, 日本語, 🧠"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_training_learns_merges_and_round_trips():
    tokenizer = ByteBPETokenizer().train(["hello hello hello", "hello there"] * 5, vocab_size=270)
    assert tokenizer.vocab_size > 256
    value = "hello there — hello"
    assert tokenizer.decode(tokenizer.encode(value)) == value


def test_save_load_preserves_encoding(tmp_path):
    tokenizer = ByteBPETokenizer().train(["abc abc abc", "abc xyz"] * 4, vocab_size=265)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = ByteBPETokenizer.load(path)
    assert restored.encode("abc xyz 🧠") == tokenizer.encode("abc xyz 🧠")


def test_invalid_ids_and_configuration():
    with pytest.raises(ValueError):
        ByteBPETokenizer().decode([999])
    with pytest.raises(ValueError):
        ByteBPETokenizer().train(["abc"], vocab_size=255)
