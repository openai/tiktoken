from pathlib import Path

import pytest

from tiktoken.load import load_tiktoken_bpe


def test_conflicting_token_ranks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    vocab = tmp_path / "test.tiktoken"
    vocab.write_bytes(b"YQ== 0\nYg== 1\nYQ== 2\n")

    with pytest.raises(ValueError, match="Conflicting ranks.*test.tiktoken"):
        load_tiktoken_bpe(str(vocab))


def test_repeated_token_with_same_rank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    vocab = tmp_path / "test.tiktoken"
    vocab.write_bytes(b"YQ== 0\nYg== 1\nYQ== 0\n")

    assert load_tiktoken_bpe(str(vocab)) == {b"a": 0, b"b": 1}
