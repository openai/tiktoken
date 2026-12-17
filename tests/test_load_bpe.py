import pytest

from tiktoken.load import load_tiktoken_bpe


def test_conflicting_token_ranks(tmp_path, monkeypatch):
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    path = tmp_path / "vocab.tiktoken"
    path.write_bytes(b"YQ== 0\nYg== 1\nYQ== 2\n")
    with pytest.raises(ValueError, match=r"Conflicting ranks 0 and 2 .*vocab\.tiktoken"):
        load_tiktoken_bpe(str(path))


def test_repeated_token_with_same_rank(tmp_path, monkeypatch):
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    path = tmp_path / "vocab.tiktoken"
    path.write_bytes(b"YQ== 0\nYg== 1\nYQ== 0\n")
    assert load_tiktoken_bpe(str(path)) == {b"a": 0, b"b": 1}
