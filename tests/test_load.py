import pytest

from tiktoken.load import load_tiktoken_bpe


def _write_bpe_file(tmp_path, monkeypatch, contents: bytes) -> str:
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    path = tmp_path / "vocab.tiktoken"
    path.write_bytes(contents)
    return str(path)


def test_load_tiktoken_bpe_valid(tmp_path, monkeypatch):
    path = _write_bpe_file(tmp_path, monkeypatch, b"YQ== 0\nYg== 1\n")
    assert load_tiktoken_bpe(path) == {b"a": 0, b"b": 1}


def test_load_tiktoken_bpe_duplicate_rank(tmp_path, monkeypatch):
    path = _write_bpe_file(tmp_path, monkeypatch, b"YQ== 0\nYg== 0\n")
    with pytest.raises(ValueError, match="Duplicate rank 0"):
        load_tiktoken_bpe(path)


def test_load_tiktoken_bpe_duplicate_token(tmp_path, monkeypatch):
    path = _write_bpe_file(tmp_path, monkeypatch, b"YQ== 0\nYQ== 1\n")
    with pytest.raises(ValueError, match="Duplicate token"):
        load_tiktoken_bpe(path)


def test_load_tiktoken_bpe_negative_rank(tmp_path, monkeypatch):
    path = _write_bpe_file(tmp_path, monkeypatch, b"YQ== -1\n")
    with pytest.raises(ValueError, match="Negative rank -1"):
        load_tiktoken_bpe(path)
